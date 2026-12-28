#include "ggml-cuda.h"
#include "ggml-lever-registry.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/qsa-sparse.cuh"
#include "ggml-cuda/qsa-sparse-plan.h"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fattn-gqa-verify.cuh"
#include "ggml-cuda/fattn-asm-gfx90a.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/exl3.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/getrows-kquant.h"
#include "ggml-cuda/kv-host-mirror.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-q8-skinny.cuh"
#include "ggml-cuda/mmq-q8-wvsk.cuh"
#include "ggml-cuda/mmq-q8-w8.cuh"
#include "ggml-cuda/mmq-q8-mf.cuh"
#include "ggml-cuda/mmq-q4-mf.cuh"
#include "ggml-cuda/mmq-q8-m1.cuh"
#include "ggml-cuda/q8m1-gemv-plan.h"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/q36-norm-w13b.cuh"
#include "ggml-cuda/ak-tf2.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/spec-sample-accept.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/ak-fused.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/topk-moe-asm-gfx90a.cuh"
#include "ggml-cuda/i8gemm-asm-gfx90a.cuh"
#include "ggml-cuda/hc-fuse.cuh"
#include "ggml-cuda/qwen4-hc-fuse.cuh"    // S1-Q4-FUSE Track A (GGML_HIP_Q4_HC_FUSE)
#include "ggml-cuda/qwen4-tail-fuse.cuh"  // S1-Q4-FUSE Track C (GGML_HIP_Q4_TAIL_FUSE)
#include "ggml-cuda/qsa-score-fuse.cuh"   // WAVE 28D (GGML_HIP_QSA_SCORE_FUSE)
#include "ggml-cuda/qsa-indexer-fuse.cuh" // WAVE 33X (GGML_HIP_QSA_IDXFUSE_W33X)
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/gdn-sublayer.cuh"
#include "ggml-cuda/inkling2-fuse.cuh"
#include "ggml-cuda/mmid-graph-cap.h"
#include "ggml-cuda/mmid.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/cafe7-mxfp4.cuh"
#include "ggml-cuda/moe-expert-group.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;
    return archNum;
}
#endif // defined(GGML_USE_HIP)

#if defined(GGML_USE_HIP) && defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>

// AITER-PORT-1 + S1 Wave 21B: rocBLAS 6.2 (CU104 gfx90a Tensile library) picks suboptimal small tiles (e.g.
// MT64x64x64 / MT64x32x64) by Euclidean-nearest table key for 27B/35B/Ink2 prefill GEMMs (n=512 and n=2048).
// Each override is an exact per-problem key (T,N,m,n,1,k,1,0,k,k,m,f16_r,f32_r,f32_r,sol_1based), verified
// <=1.0e-6 rel_l2 vs default on MI210 (1.04x-3.89x op speedups). Tensile still calls canSolve() on each forced
// solution (any library mismatch falls back cleanly). GGML_HIP_GEMM_DOWN_TILE=0 disables; a user-set
// ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH is never replaced.
static void ggml_cuda_install_gemm_down_override(int cc) {
    static const char csv[] =
        // 27B pp512 (1.18x - 3.02x)
        "T,N,5120,512,1,17408,1,0,17408,17408,5120,f16_r,f32_r,f32_r,606625619\n"
        "T,N,5120,512,1,6144,1,0,6144,6144,5120,f16_r,f32_r,f32_r,606625619\n"
        "T,N,10240,512,1,5120,1,0,5120,5120,10240,f16_r,f32_r,f32_r,606625553\n"
        "T,N,6144,512,1,5120,1,0,5120,5120,6144,f16_r,f32_r,f32_r,606603516\n"
        // 27B pp2048 (1.04x - 3.89x)
        "T,N,5120,2048,1,17408,1,0,17408,17408,5120,f16_r,f32_r,f32_r,606603466\n"
        "T,N,17408,2048,1,5120,1,0,5120,5120,17408,f16_r,f32_r,f32_r,606603455\n"
        "T,N,5120,2048,1,6144,1,0,6144,6144,5120,f16_r,f32_r,f32_r,606625557\n"
        "T,N,10240,2048,1,5120,1,0,5120,5120,10240,f16_r,f32_r,f32_r,606603520\n"
        "T,N,6144,2048,1,5120,1,0,5120,5120,6144,f16_r,f32_r,f32_r,606603520\n"
        // 35B-A3B pp512 (1.06x - 1.59x)
        "T,N,8192,512,1,2048,1,0,2048,2048,8192,f16_r,f32_r,f32_r,606603521\n"
        "T,N,2048,512,1,4096,1,0,4096,4096,2048,f16_r,f32_r,f32_r,606603451\n"
        "T,N,4096,512,1,2048,1,0,2048,2048,4096,f16_r,f32_r,f32_r,606603512\n"
        "T,N,512,512,1,2048,1,0,2048,2048,512,f16_r,f32_r,f32_r,606603518\n";
    const char * e = getenv("GGML_HIP_GEMM_DOWN_TILE");
    if ((e != nullptr && atoi(e) == 0) || getenv("ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH") != nullptr || !GGML_CUDA_CC_IS_CDNA2(cc)) {
        return;
    }
    const int fd = memfd_create("ggml_gemm_down_override", 0);
    if (fd < 0 || write(fd, csv, sizeof(csv) - 1) != (ssize_t) (sizeof(csv) - 1)) {
        GGML_LOG_WARN("%s: could not create the rocBLAS override, using default GEMM selection\n", __func__);
        if (fd >= 0) { close(fd); }
        return;
    }
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);  // fd stays open for the process: rocBLAS opens it lazily
    setenv("ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH", path, 0);
    GGML_LOG_INFO("%s: GGML_HIP_GEMM_DOWN_TILE rocBLAS override installed (13 CDNA2 prefill shapes)\n", __func__);
}
#endif

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
#if defined(GGML_USE_HIP)
        info.devices[id].integrated = prop.integrated;
#else
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
#endif
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

#ifndef GGML_USE_MUSA
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;
#else
        info.devices[id].supports_cooperative_launch = false;
#endif // !(GGML_USE_MUSA)

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        // FIXME: Ensure compatibility with varying warp sizes across different MUSA archs.
        info.devices[id].warp_size = 32;
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

#if defined(GGML_USE_HIP) && defined(__linux__)
    if (info.device_count > 0) {
        ggml_cuda_install_gemm_down_override(info.devices[0].cc);
    }
#endif

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instance != nullptr;
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

// [V141-CAPTURE-SAFE] number of graph captures the CALLING thread has open (begin..end of ggml_cuda_graph capture).
static thread_local int ggml_cuda_tls_capture_depth = 0;

// [V141-CAPTURE-SAFE] HIP: a cudaStreamWaitEvent issued from one thread while ANY stream of the process is in graph
// capture on another thread fails with hipErrorStreamCaptureIsolation (905), even in Relaxed mode and even when neither
// the waiting stream nor the event belongs to the capture. Cross-stream waits issued outside a capture (cross-backend
// copies, scheduler event waits, hybrid offload, KV host mirror, 2-GPU allreduce) therefore take ggml_cuda_lock, wait
// on ggml_cuda_lock_cv until ggml_cuda_lock_counter (captures in flight) is 0, and enqueue the wait while still holding
// the lock (capture begin increments the counter under the same lock, so no capture can start in between). A thread
// that is itself capturing (fork/join waits that are part of its own graph) waits directly: blocking it on the counter
// it holds would self-deadlock. CUDA builds call cudaStreamWaitEvent directly.
cudaError_t ggml_cuda_stream_wait_event_capture_safe(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
#if defined(GGML_USE_HIP)
    if (ggml_cuda_tls_capture_depth > 0) {
        return cudaStreamWaitEvent(stream, event, flags);
    }
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });
    return cudaStreamWaitEvent(stream, event, flags);
#else
    return cudaStreamWaitEvent(stream, event, flags);
#endif // defined(GGML_USE_HIP)
}

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GRAPHS)
void ggml_cuda_mmvq_q8_1_graph_cache_clear(ggml_backend_cuda_context * ctx);
#endif

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

#if defined(GGML_USE_HIP) && defined(GGML_HIP_GRAPHS)
    ggml_cuda_mmvq_q8_1_graph_cache_clear(this);
#endif

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (h20_src1_buf != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(h20_src1_buf));
        h20_src1_buf = nullptr;
    }
    for (void * p : w39_q8_buffers) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(p));
    }
    if (w40_q8_buf != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(w40_q8_buf));
        w40_q8_buf = nullptr;
    }
    if (mmid_compact_buf != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(mmid_compact_buf));
        mmid_compact_buf = nullptr;
    }
    if (q8_m1_preq_buf != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(q8_m1_preq_buf));
        q8_m1_preq_buf = nullptr;
    }
    if (gdn_sublayer_conv_counts != nullptr || gdn_sublayer_rms_counts != nullptr || gdn_sublayer_rms_ss != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (gdn_sublayer_conv_counts != nullptr) {
            CUDA_CHECK(cudaFree(gdn_sublayer_conv_counts));
            gdn_sublayer_conv_counts     = nullptr;
            gdn_sublayer_conv_counts_cap = 0;
        }
        if (gdn_sublayer_rms_counts != nullptr) {
            CUDA_CHECK(cudaFree(gdn_sublayer_rms_counts));
            gdn_sublayer_rms_counts     = nullptr;
            gdn_sublayer_rms_counts_cap = 0;
        }
        if (gdn_sublayer_rms_ss != nullptr) {
            CUDA_CHECK(cudaFree(gdn_sublayer_rms_ss));
            gdn_sublayer_rms_ss     = nullptr;
            gdn_sublayer_rms_ss_cap = 0;
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
        }
        if (cublas_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasDestroy(cublas_handles[i]));
        }
    }
}


// WAVE 19C-1 (GGML_HIP_STAGED_H2D=1): Per-device pinned host staging ring for small host->device
// ggml_backend_cuda_cpy_tensor_async calls (e.g. CPU->ROCm0 graph input copies: inp_tokens, inp_pos,
// kq_mask, k_idxs, v_idxs, s_copy). Runs directly on cuda_ctx_dst->stream() with ZERO hipStreamSynchronize
// calls (~220-330 us/tok saved across 27B, 35B-A3B, and Ink2) and ZERO cross-stream event overhead.
#if defined(GGML_USE_HIP)
static bool ggml_cuda_moe_staged_h2d_enabled() {
    static const bool on = []() {
        const char * v = getenv("GGML_HIP_MOE_STAGED_H2D");
        return v != nullptr && atoi(v) != 0;
    }();
    return on;
}

static bool ggml_cuda_staged_h2d_enabled() {
    static const bool on = []() {
        const char * v = getenv("GGML_HIP_STAGED_H2D");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

struct ggml_cuda_staged_h2d_dev {
    static constexpr size_t RING_BYTES      = 2 * 1024 * 1024;
    static constexpr size_t MAX_STAGE_BYTES = 256 * 1024;
    static constexpr size_t MOE_RING_BYTES  = 8 * 1024 * 1024;

    std::mutex   mtx;
    size_t       ring_bytes  = ggml_cuda_moe_staged_h2d_enabled() ? MOE_RING_BYTES : RING_BYTES;
    cudaStream_t last_stream = nullptr;
    char *       ring        = nullptr;
    size_t       ring_off    = 0;
    bool         init_done   = false;
    bool         init_ok     = false;
};

static ggml_cuda_staged_h2d_dev g_staged_h2d[GGML_CUDA_MAX_DEVICES];

static bool ggml_cuda_staged_h2d_copy_on_stream(int device, cudaStream_t stream, void * dst, const void * src, size_t size, bool expert = false) {
    const size_t max_stage = expert && ggml_cuda_moe_staged_h2d_enabled() ?
        ggml_cuda_staged_h2d_dev::MOE_RING_BYTES : ggml_cuda_staged_h2d_dev::MAX_STAGE_BYTES;
    if (!ggml_cuda_staged_h2d_enabled() || device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
        size == 0 || size > max_stage) {
        return false;
    }
    auto & st = g_staged_h2d[device];
    std::lock_guard<std::mutex> lock(st.mtx);
    if (!st.init_done) {
        st.init_done = true;
        ggml_cuda_set_device(device);
        // The explicit MoE opt-in permits only this bounded allocation even with GGML_CUDA_NO_PINNED.
        if (hipHostMalloc((void **) &st.ring, st.ring_bytes, hipHostMallocDefault) == hipSuccess) {
            st.init_ok = true;
        } else {
            (void) hipGetLastError();
            st.init_ok = false;
        }
    }
    if (!st.init_ok) {
        return false;
    }
    const size_t padded = (size + 63u) & ~size_t(63u);
    if (st.last_stream != nullptr && st.last_stream != stream) {
        // Previous stream may belong to a destroyed llama_context; device sync avoids dangling stream handles.
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaDeviceSynchronize());
        st.ring_off = 0;
    } else if (st.ring_off + padded > st.ring_bytes) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        st.ring_off = 0;
    }
    memcpy(st.ring + st.ring_off, src, size);
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaMemcpyAsync(dst, st.ring + st.ring_off, size, cudaMemcpyHostToDevice, stream));
    st.ring_off    += padded;
    st.last_stream  = stream;
    return true;
}
#else
static inline bool ggml_cuda_staged_h2d_copy_on_stream(int, cudaStream_t, void *, const void *, size_t) { return false; }
#endif

// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    ggml_cuda_q8ip_forget_range(ctx->dev_ptr, buffer->size);
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_q8ip_before_write(tensor, offset, size, cudaStreamPerThread);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_q8ip_before_write(tensor, offset, size, cudaStreamPerThread);
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    ggml_cuda_q8ip_after_write(tensor, offset, size,
        ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS, cudaStreamPerThread);
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_q8ip_get(tensor, data, offset, size)) {   // packed in place: return the natural layout
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_q8ip_before_write(tensor, offset, (n_copies - 1) * stride_tensor + size, cudaStreamPerThread);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_q8ip_is_packed(tensor->view_src ? tensor->view_src : tensor)) {
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_cuda_q8ip_get(tensor, (char *) data + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_cuda_q8w8_invalidate(dst->data, ggml_nbytes(dst));   // Q8W8 design 5 packed-copy cache
    if (ggml_cuda_q8ip_any() && (ggml_cuda_q8ip_is_packed(src->view_src ? src->view_src : src) ||
                                 ggml_cuda_q8ip_is_packed(dst->view_src ? dst->view_src : dst))) {
        return false;   // in-place packed Q8_0: generic get_tensor / set_tensor path (layout-aware)
    }
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_q8ip_forget_range(ctx->dev_ptr, buffer->size);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

// mapped host buffer type (HIP only)

#ifdef GGML_USE_HIP
static const char * ggml_backend_cuda_mapped_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_MappedHost";

    GGML_UNUSED(buft);
}

static void ggml_backend_cuda_mapped_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(hipHostFree(buffer->context));
}

static ggml_backend_buffer_t ggml_backend_cuda_mapped_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    unsigned int flags = hipHostMallocMapped | hipHostMallocPortable;
#ifdef hipHostMallocNumaUser
    flags |= hipHostMallocNumaUser;
#endif

    void * ptr = nullptr;
    // size 0 is the loader's no_alloc dummy buffer
    const hipError_t err = hipHostMalloc(&ptr, size > 0 ? size : 1, flags);
    if (err != hipSuccess || ptr == nullptr) {
        (void) hipGetLastError();
        GGML_LOG_ERROR("%s: failed to allocate %.2f MiB of mapped host memory: %s\n", __func__,
                size / 1024.0 / 1024.0, hipGetErrorString(err));
        return nullptr;
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_mapped_host_buffer_free_buffer;

    return buffer;
}

static bool ggml_backend_buft_is_cuda_mapped_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_mapped_host_buffer_type_name;
}
#endif // GGML_USE_HIP

ggml_backend_buffer_type_t ggml_backend_cuda_mapped_host_buffer_type(void) {
#ifdef GGML_USE_HIP
    if (ggml_backend_reg_dev_count(ggml_backend_cuda_reg()) == 0) {
        return nullptr;
    }

    static struct ggml_backend_buffer_type buft_mapped_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_mapped_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_mapped_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &buft_mapped_host;
#else
    return nullptr;
#endif
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), main_stream));
#if defined(GGML_USE_HIP)
    {
        // deterministic rocBLAS GEMMs: forbid atomics (default ON; GGML_HIP_NO_ATOMICS=0 opts out). Set once per handle.
        static const bool no_atomics = [] { const char * v = getenv("GGML_HIP_NO_ATOMICS"); return v == nullptr || atoi(v) != 0; }();
        static thread_local cublasHandle_t last_handle = nullptr;
        cublasHandle_t h = ctx.cublas_handle();
        if (no_atomics && h != last_handle) {
            CUBLAS_CHECK(hipblasSetAtomicsMode(h, HIPBLAS_ATOMICS_NOT_ALLOWED));
            last_handle = h;
        }
    }
#endif // defined(GGML_USE_HIP)

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            bool h20_done = false;
            if constexpr (compute_type == GGML_TYPE_F16) {
                if (ggml_cuda_q8ip_any() && ggml_cuda_q8ip_is_q8wp(src0)) {   // Q8-W8-INPLACE-E2E-1: q8wp layout
                    ggml_cuda_q8wp_convert_f16(src0->data, (half *) src0_alloc.get(), ne01, ne00, main_stream);
                    h20_done = true;
                } else
                if (ggml_cuda_q8ip_any() && ggml_cuda_q8ip_is_stage(src0)) {   // DTREE-0-Q8MF-PACKED-CONSUMERS
                    ggml_cuda_h20_convert_q8_0_packed_f16(src0->data, (half *) src0_alloc.get(), ggml_nelements(src0), ne00 / QK8_0, main_stream);
                    h20_done = true;
                } else
                h20_done = ggml_cuda_h20_convert_f16(src0->type, src0->data, (half *) src0_alloc.get(), ggml_nelements(src0), main_stream);
            }
            if (!h20_done) {
                const auto convert_func = traits::convert(src0->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            }
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    // C8-5-H20: reuse the f16 copy of src1 made by the previous GEMM on the same tensor (same graph
    // evaluation, same stream, not under stream capture). Only for the contiguous F32 -> F16 case.
    bool h20_reuse = false;
    if constexpr (compute_type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_F32 && ggml_is_contiguously_allocated(src1) && ggml_cuda_h20_reuse_enabled()) {
            bool capturing = false;
#ifdef USE_CUDA_GRAPH
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(main_stream, &cap));
            capturing = cap != cudaStreamCaptureStatusNone;
#endif // USE_CUDA_GRAPH
            const size_t need = ggml_nelements(src1)*sizeof(half);
            if (!capturing && need <= ((size_t) 512 << 20)) {
                h20_reuse = true;
                const bool hit = ctx.h20_src1_buf != nullptr && ctx.h20_src1_key == src1 && ctx.h20_src1_data == src1->data &&
                    ctx.h20_src1_strm == main_stream && ctx.h20_src1_epoch == ctx.graph_compute_epoch &&
                    memcmp(ctx.h20_src1_ne, src1->ne, sizeof(ctx.h20_src1_ne)) == 0 &&
                    memcmp(ctx.h20_src1_nb, src1->nb, sizeof(ctx.h20_src1_nb)) == 0;
                if (hit) {
                    static std::atomic<bool> h20_hit_logged{false};
                    if (!h20_hit_logged.exchange(true)) {
                        GGML_LOG_INFO("ggml_cuda_h20: GGML_HIP_H20_REUSE src1 f16 reuse hit\n");
                    }
                }
                if (!hit) {
                    if (need > ctx.h20_src1_cap) {
                        if (ctx.h20_src1_buf != nullptr) {
                            CUDA_CHECK(cudaStreamSynchronize(main_stream));
                            CUDA_CHECK(cudaDeviceSynchronize());
                            CUDA_CHECK(cudaFree(ctx.h20_src1_buf));
                            ctx.h20_src1_buf = nullptr;
                            ctx.h20_src1_cap = 0;
                        }
                        const size_t cap_bytes = GGML_PAD(need, (size_t) 2 << 20);
                        if (cudaMalloc(&ctx.h20_src1_buf, cap_bytes) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ctx.h20_src1_buf = nullptr;
                            h20_reuse = false;
                        } else {
                            ctx.h20_src1_cap = cap_bytes;
                        }
                    }
                    if (h20_reuse) {
                        if (!ggml_cuda_h20_convert_f16(GGML_TYPE_F32, src1->data, (half *) ctx.h20_src1_buf, ggml_nelements(src1), main_stream)) {
                            const auto convert_func = traits::convert(src1->type);
                            convert_func(src1->data, (cuda_t *) ctx.h20_src1_buf, ggml_nelements(src1), main_stream);
                        }
                        ctx.h20_src1_key   = src1;
                        ctx.h20_src1_data  = src1->data;
                        ctx.h20_src1_strm  = main_stream;
                        ctx.h20_src1_epoch = ctx.graph_compute_epoch;
                        memcpy(ctx.h20_src1_ne, src1->ne, sizeof(ctx.h20_src1_ne));
                        memcpy(ctx.h20_src1_nb, src1->nb, sizeof(ctx.h20_src1_nb));
                    }
                }
            }
        }
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else if (h20_reuse) {
        src1_ptr = (const cuda_t *) ctx.h20_src1_buf;
        // contiguously allocated F32 (block size 1): the f16 copy keeps the same element strides
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            bool h20_done = false;
            if constexpr (compute_type == GGML_TYPE_F16) {
                h20_done = ggml_cuda_h20_convert_f16(src1->type, src1->data, (half *) src1_alloc.get(), ggml_nelements(src1), main_stream);
            }
            if (!h20_done) {
                const auto convert_func = traits::convert(src1->type);
                GGML_ASSERT(convert_func != nullptr);
                convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            }
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    bool bf16_seam = false;
    if constexpr (compute_type == GGML_TYPE_BF16) {
        bf16_seam = !prefer_f32_output && ctx.hc_bf16_seams.count(dst) != 0;
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            // The planner reserves the full F32 allocation through the sole HC reader.
            dst_ptr = bf16_seam ? (char *) dst_ddf : (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ne0));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ne0,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ne0, ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (bf16_seam) {
        ctx.hc_bf16_seams.at(dst) = true;
    } else if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type)) {
        compute_type = fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(ggml_cuda_info().devices[ctx.device].cc)) {
        compute_type = GGML_TYPE_F32;
    }
    if (dst->op_params[0] == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// V141-MOE-EXPERT-GROUPING-CLEANROOM-1: opt-in (GGML_MOE_EXPERT_GROUPING=1) expert-keyed grouped MUL_MAT_ID for
// B in [3, 16]; default 0 never enters the grouped path. See moe-expert-group.cuh.
static bool ggml_cuda_moe_expert_grouping_enabled() {
    static const bool on = ggml_moe_expert_group::parse_lever(getenv("GGML_MOE_EXPERT_GROUPING"));
    return on;
}

// true when an eligible-width MUL_MAT_ID node may take the (host-synchronizing) grouped path
static bool ggml_cuda_moe_expert_grouping_claims(const ggml_tensor * node) {
    return node->op == GGML_OP_MUL_MAT_ID && ggml_cuda_moe_expert_grouping_enabled() &&
           node->ne[2] >= ggml_moe_expert_group::MIN_ROWS && node->ne[2] <= ggml_moe_expert_group::MAX_ROWS;
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr,
                                          const ggml_tensor * ffn_up_clamp = nullptr,
                                          const ggml_tensor * ffn_gate_clamp = nullptr) {
    // CAFE-7 (opt-in): keep exact MXFP4 matmuls on the unfused direct-packed parity kernel
    if (ggml_cuda_cafe7_mxfp4_exact_applies(ffn_up->src[0], ffn_up->src[1],
            ffn_up->op == GGML_OP_MUL_MAT_ID ? ffn_up->src[2] : nullptr, ffn_up) ||
            ggml_type_is_exl3(ffn_up->src[0]->type) || ggml_type_is_exl3(ffn_gate->src[0]->type) ||
            ggml_cuda_moe_expert_grouping_claims(ffn_up)) {
        return false;
    }
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (ggml_cuda_q8ip_any() && (ggml_cuda_q8ip_is_packed(ffn_up->src[0]) || ggml_cuda_q8ip_is_packed(ffn_gate->src[0]))) {
        return false;   // in-place packed weight: no fused path reads the packed layout
    }

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if ((ffn_up_clamp != nullptr) != (ffn_gate_clamp != nullptr)) {
        return false;
    }
    if (ffn_up_clamp && (ffn_up_clamp->op != GGML_OP_CLAMP || ffn_gate_clamp->op != GGML_OP_CLAMP ||
            ffn_up_clamp->src[0] != ffn_up_out || ffn_gate_clamp->src[0] != ffn_gate_out)) {
        return false;
    }

    if (glu->src[0] != (ffn_gate_clamp ? ffn_gate_clamp : ffn_gate_out) ||
        glu->src[1] != (ffn_up_clamp   ? ffn_up_clamp   : ffn_up_out)) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 3> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->buffer == nullptr || b->buffer == nullptr) {
        return false;
    }
    const uintptr_t a_start = (uintptr_t) a->data;
    const uintptr_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, const_cast<ggml_tensor *>(a));

    const uintptr_t b_start = (uintptr_t) b->data;
    const uintptr_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, const_cast<ggml_tensor *>(b));

    return (b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end);
}

static bool ggml_cuda_should_fuse_glu_mmq(const ggml_tensor * glu, const ggml_tensor * dst, const int cc) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_GLU_MMQ");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled) {
        return false;
    }
    if (dst->op == GGML_OP_MUL_MAT_ID && glu->ne[1] == 1 && dst->src[2]->ne[0] > 1) {
        return false;
    }

    const ggml_tensor * weight = dst->src[0];
    if (ggml_type_is_exl3(weight->type)) {
        return false;
    }
    const ggml_tensor * gate   = glu->src[0];
    const ggml_tensor * up     = glu->src[1] != nullptr ? glu->src[1] : gate;

    // C25 hijack guard: never fuse over in-place packed weights (I8PC/V5I/q8wp/TF2-G2)
    if (ggml_cuda_q8ip_any() && ggml_cuda_q8ip_is_packed(weight->view_src ? weight->view_src : weight)) {
        return false;
    }

    // GGML_HIP_Q4_MF (default off): this weight runs on the streaming MFMA path, whose pre-pass takes the same GLUs at every M
    const bool use_q4_mf = dst->op == GGML_OP_MUL_MAT && ggml_cuda_q4_mf_eligible(weight, glu, dst, cc);

    // native FP4 has its own activation quantization path
    const bool native_fp4 = blackwell_mma_available(cc) && (weight->type == GGML_TYPE_MXFP4);

    // a padded weight buffer gets cleared on first use; the fused path must not skip that
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(weight) != ggml_backend_buffer_get_alloc_size(weight->buffer, const_cast<ggml_tensor *>(weight)) && weight->view_src;

    const bool layout_ok =
        gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        glu->ne[0] % 4 == 0 &&
        ggml_is_contiguous(glu) && ggml_is_contiguous(gate) && ggml_is_contiguous(up) &&
        ((uintptr_t) gate->data % sizeof(float4) == 0) && ((uintptr_t) up->data % sizeof(float4) == 0);

    // C25 hijack guard: only fuse on genuine prefill MMQ (ne1/ne2 > 16, protecting q8mf/q8wvsk/q8sk/AK-MMID-SPLIT16)
    const bool use_mmq = dst->op == GGML_OP_MUL_MAT ?
        (glu->ne[1] > 16 &&
            !ggml_cuda_should_use_mmvq(weight->type, cc, glu->ne[1]) &&
            ggml_cuda_should_use_mmq(weight->type, cc, glu->ne[1], /*n_experts=*/0)) :
        (glu->ne[2] > std::max<int64_t>(16, ggml_cuda_mmvq_mmid_effective_max_batch(weight->type, cc)) &&
            ggml_cuda_should_use_mmq(weight->type, cc, glu->ne[2], weight->ne[2]));

    static constexpr std::array<ggml_glu_op, 3> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI };

    return layout_ok && !native_fp4 && !bad_padding_clear && (use_mmq || use_q4_mf) &&
        std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) != valid_glu_ops.end();
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    if (ggml_cuda_q8ip_is_packed(src0)) {
        return false;
    }
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

// Wave 41 Q38FN routed MoE (GGML_HIP_Q38FN_W41, default 2, 0 = off). See q38fn-moe-w41.cuh.
bool ggml_cuda_q38fn_w41_eligible(
    const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids, const ggml_tensor * dst,
    const ggml_cuda_mm_fusion_args_host * fusion, int cc);
void ggml_cuda_q38fn_w41_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph);

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const ggml_cuda_mm_fusion_args_host * fusion = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    // CAFE-7 (opt-in): keep exact MXFP4 matmuls on the unfused direct-packed parity kernel
    if (ggml_cuda_cafe7_mxfp4_exact_applies(src0, tensor->src[1], tensor->op == GGML_OP_MUL_MAT_ID ? tensor->src[2] : nullptr, tensor) ||
            ggml_type_is_exl3(src0->type) || ggml_cuda_moe_expert_grouping_claims(tensor)) {
        return false;
    }
    if (ggml_cuda_q8ip_is_packed(src0)) {
        return false;
    }
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;
    const bool bad_gate_padding_clear = fusion != nullptr && fusion->gate != nullptr &&
                                   ggml_backend_buffer_get_usage(fusion->gate->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(fusion->gate) != ggml_backend_buffer_get_alloc_size(fusion->gate->buffer, const_cast<ggml_tensor *>(fusion->gate)) &&
                                   fusion->gate->view_src;

    const int device    = ggml_cuda_get_device();
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    // fusion is not universally faster on Pascal
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
#if defined(GGML_USE_HIP)
        // INK2-MMID-COMPACT-FUSION-1: lift ncols_dst==1 restriction when CDNA2 compact WPR fusion applies
        // (gated by GGML_HIP_MMID_COMPACT_FUSE=1; =0 restores exact 243a429a9 behavior).
        if (fusion != nullptr && !bad_padding_clear && !bad_gate_padding_clear &&
            src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && src1->ne[1] > 0 &&
            (ggml_cuda_q4_moe_w40_eligible(src0, src1, tensor->src[2], dst, fusion, cc) ||
             ggml_cuda_q38fn_w41_eligible(src0, src1, tensor->src[2], dst, fusion, cc) ||
             ggml_cuda_q4_moe_w39_eligible(src0, src1, tensor->src[2], dst, fusion, cc) ||
             ggml_cuda_mmid_compact_wpr_fusion_applies(src0, src1, dst, fusion, cc, warp_size) ||
             ggml_cuda_q8_moe_pair_fusion_eligible(src0, src1, tensor->src[2], fusion))) {
            return true;
        }
#else
        GGML_UNUSED_VARS(fusion, bad_gate_padding_clear, warp_size);
#endif
        return false;
    }

    bool use_mul_mat_vec_q = src0->type != GGML_TYPE_TQ1_0 && ggml_is_quantized(src0->type) && !bad_padding_clear && !bad_gate_padding_clear &&
                             src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                             src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    return use_mul_mat_vec_q;
}

// CH-9: verbosity LEVEL, not a bool. Level 1 keeps the original Q8_0-only behaviour
// (the MMVQ->MMQ campaign only ever cared about Q8_0). Level 2 logs EVERY type, which
// is what makes the instrument usable as a diagnostic: at level 1 an empty log is
// ambiguous between "no Q8_0 matmul was routed" and "the instrument never fired at
// all", and DF2-6 lost its mandated routing evidence to exactly that ambiguity.
static int ggml_cuda_log_mmvq_route_level() {
    static const int level = []() {
        const char * s = getenv("GGML_CUDA_LOG_MMVQ_ROUTE");
        return s == nullptr ? 0 : atoi(s);
    }();
    return level;
}

static bool ggml_cuda_log_mmvq_route_enabled() {
    return ggml_cuda_log_mmvq_route_level() != 0;
}

static void ggml_cuda_log_mul_mat_route(
        const char * route,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst,
        int cc,
        int64_t ne11) {
    const int level = ggml_cuda_log_mmvq_route_level();
    if (level == 0 || (level < 2 && src0->type != GGML_TYPE_Q8_0)) {
        return;
    }

    GGML_LOG_INFO(
        "GGML_CUDA_MUL_MAT_ROUTE route=%s src0=%s src1=%s dst=%s type=%s cc=%d "
        "src0_ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] "
        "src1_ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] "
        "dst_ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] ne11=%" PRId64 "\n",
        route,
        src0->name, src1->name, dst->name,
        ggml_type_name(src0->type),
        cc,
        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
        dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
        ne11);
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (ggml_type_is_exl3(src0->type)) {
        if (ggml_lever_enabled(GGML_LEVER_G8_EXL3_TRANSFORM_FOLD)) { ggml_lever_record_fire(GGML_LEVER_G8_EXL3_TRANSFORM_FOLD, 0); }
        ggml_cuda_exl3_mul_mat(ctx, dst);
        return;
    }
    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    if (src0->type == GGML_TYPE_TQ1_0) {
        if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ne11 <= 8 &&
                ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
            ggml_cuda_mul_mat_vec_tq1_0(ctx, src0, src1, dst);
        } else {
            ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        }
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // CAFE-7 (P4): opt-in (GGML_CUDA_CAFE7_MXFP4_EXACT=1) direct-packed MXFP4 exact-parity path; off by default.
    if (!bad_padding_clear && ggml_cuda_cafe7_mxfp4_exact_applies(src0, src1, nullptr, dst)) {
        ggml_cuda_log_mul_mat_route("CAFE7_MXFP4_EXACT", src0, src1, dst, cc, ne11);
        ggml_cuda_cafe7_mxfp4_exact_mul_mat(ctx, src0, src1, nullptr, dst);
        return;
    }

    // DTREE-0-Q8MF-REPACK-INPLACE: an in-place packed weight is read directly by V3 at n <= 16 (any n >= 1);
    // other shapes reach here only with a substituted natural copy (ggml_cuda_compute_forward).
    // Q8-W8-INPLACE-E2E-1: a q8wp in-place weight at n 1..8 is read by q8wp directly (GGML_HIP_Q8W8=4 + Q8W8_INPLACE)
    if (ggml_cuda_q8ip_any() && ggml_cuda_q8_w8_packed_handles(src0, src1, dst, cc)) {
        ggml_cuda_log_mul_mat_route("Q8_W8_INPLACE", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_q8_w8(ctx, src0, src1, dst);
        return;
    }
    if (ggml_cuda_q8ip_any() && ggml_cuda_q8ip_mf_handles(src0, src1, dst)) {
        ggml_cuda_log_mul_mat_route("Q8_MF_INPLACE", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_q8_mf(ctx, src0, src1, dst);
        return;
    }
    // DTREE-0-Q8MF-PACKED-CONSUMERS: prefill MMQ reads the packed layout (compute_forward skipped the natural copy)
    if (ggml_cuda_q8ip_any() && ggml_cuda_q8ip_mmq_handles(src0, src1, dst, cc)) {
        ggml_cuda_log_mul_mat_route("MMQ_Q8_INPLACE", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_q8ip_any() && ggml_cuda_q8ip_blas_handles(src0, src1, dst, cc)) {   // packed -> f16 convert + cuBLAS
        ggml_cuda_log_mul_mat_route("CUBLAS_Q8_INPLACE", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
        return;
    }
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_log_mul_mat_route("CUBLAS_PRECHECK", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

    if (ggml_cuda_should_use_mmvf_tiny_k(src0, src1, dst, cc)) {
        ggml_cuda_log_mul_mat_route("MMVF_TINY_K", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_f32_tiny_k(ctx, src0, src1, dst);
        return;
    }

    // AK-A3B-VERIFY-CHUNK: on CDNA a float/half src0 whose ne11 exceeds the MMVF cap (C19 default 8) falls to MMF, which
    // runs the Qwen3.6-35B-A3B F32 router (ffn_gate_inp, 256 x 2048) at ~114 us/layer vs ~11 us on MMVF (~4.4 ms per
    // verify step; tree verify at 12 columns pays it under C19). GGML_HIP_MMVF_CHUNK=N (1..MMVF_MAX_BATCH_SIZE,
    // 0/unset = off) splits a 2D src1 with N < ne11 <= 2*MMVF_MAX_BATCH_SIZE into column chunks of <= N, each on MMVF;
    // src0 (<= 4 MiB) is re-read from L2. [C20] Default 8 (=0 off); inert when ne11 <= 8 (np1 verify).
    {
        static const int chunk_n = []() {
            const char * s = getenv("GGML_HIP_MMVF_CHUNK");
            const int n = s ? atoi(s) : 8;   // [C20] default 8 (497f13679 KEEP: served A3B np4+MTP +8.2 %); =0 turns it off
            return (n >= 1 && n <= MMVF_MAX_BATCH_SIZE) ? n : 0;
        }();
        if (chunk_n > 0 && GGML_CUDA_CC_IS_AMD(cc) &&
            (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            ne11 > chunk_n && ne11 <= 2*MMVF_MAX_BATCH_SIZE &&
            !ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11) &&
            ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, chunk_n) &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ggml_nbytes(src0) <= (4u << 20) &&
            !bad_padding_clear && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
            // WAVE 17D: on CDNA2 when ne11 is in 9..16 and chunk_n == 8, run single-launch
            // mul_mat_vec_f_cdna_m16 (reads src0 once, 1 barrier instead of 2 launches x 17 barriers).
            if (chunk_n == MMVF_MAX_BATCH_SIZE && GGML_CUDA_CC_IS_CDNA2(cc) &&
                ne11 > MMVF_MAX_BATCH_SIZE && ne11 <= 2 * MMVF_MAX_BATCH_SIZE &&
                (src1->nb[1] / sizeof(float)) % 2 == 0) {
                ggml_cuda_log_mul_mat_route("MMVF_CDNA_M16", src0, src1, dst, cc, ne11);
                ggml_cuda_mul_mat_vec_f_cdna_m16(ctx, src0, src1, dst);
                return;
            }
            ggml_cuda_log_mul_mat_route("MMVF_CHUNK", src0, src1, dst, cc, ne11);
            for (int64_t i1 = 0; i1 < ne11; i1 += chunk_n) {
                const int64_t n1 = std::min<int64_t>(chunk_n, ne11 - i1);
                ggml_tensor s1 = *src1;
                ggml_tensor d  = *dst;
                s1.ne[1] = n1; s1.data = (char *) src1->data + i1*src1->nb[1];
                d.ne[1]  = n1; d.data  = (char *) dst->data  + i1*dst->nb[1];
                for (int i = 2; i < GGML_MAX_DIMS; ++i) {
                    s1.nb[i] = s1.nb[1]*n1;
                    d.nb[i]  = d.nb[1]*n1;
                }
                ggml_cuda_mul_mat_vec_f(ctx, src0, &s1, nullptr, &d);
            }
            return;
        }
    }
    if (ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_log_mul_mat_route("MMVF", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_log_mul_mat_route("MMF", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // Q8-W8-GEMV-1: opt-in GGML_HIP_Q8W8=1 w8 Q8_0 GEMV (ne11 == 8, CDNA2, > 8 MiB), ahead of Q8_MF and q8wv.
    // Default OFF: unset or != 1 leaves the C21 routes byte-identical.
    if (ggml_cuda_q8_w8_eligible(src0, src1, dst, cc)) {
        ggml_cuda_log_mul_mat_route("Q8_W8", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_q8_w8(ctx, src0, src1, dst);
        return;
    }
    // Q8-BW-HYBRID-M1-MF6: at M==1 (ne11 == 1) on CDNA2 with natural-layout Q8_0 weights,
    // dispatch q8m1_gemv ahead of Q8_MF (GGML_HIP_Q8_MF=1..6) when GGML_HIP_Q8_M1_BEFORE_MF=1
    // (default ON unless GGML_HIP_Q8_M1_OPT=0; =0 restores exact C27-r4 order).
    // M=2..16 continues routing to Q8_MF / Q8_WVSK unchanged; fused MUL_MAT+ADD x_bias at M==1
    // already dispatches to q8m1_gemv via ggml_cuda_should_fuse_mul_mat_vec_q -> ggml_cuda_mul_mat_vec_q.
    if (q8m1_should_dispatch_before_mf(ne11, true, ggml_cuda_q8_m1_before_mf_enabled(),
            GGML_CUDA_CC_IS_CDNA2(cc), ggml_cuda_q8ip_is_packed(src0)) &&
        ggml_cuda_q8_m1_opt_try(ctx, src0, src1, nullptr, dst, nullptr)) {
        ggml_cuda_log_mul_mat_route("Q8_M1_OPT", src0, src1, dst, cc, ne11);
        return;
    }
    // DTREE-0-Q8MF-V2: stream-K MFMA small-M Q8_0 path (M 9..16, > 6 MiB, K % 256 == 0, CDNA2); OPT-IN
    // GGML_HIP_Q8_MF=1 (int8 mfma_i32_16x16x16i8) or =2 (f16 mfma_f32_32x32x8f16, in-register dequant), ahead of wvsk.
    // DTREE-0-Q8MF-V3: =3 / =4 select the V3 memory path (int8 / f16 16x16x16 MFMA), same eligibility.
    if (ggml_cuda_q8_mf_eligible(src0, src1, dst, cc)) {
        ggml_cuda_log_mul_mat_route("Q8_MF", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_q8_mf(ctx, src0, src1, dst);
        return;
    }
    // AK-ASM-H1b: wvSplitK-style Q8_0 path for LARGE weights (> 6 MiB; GGML_HIP_Q8_WVSK=0 disables -> C6 route).
    if (ggml_cuda_q8_wvsk_eligible(src0, src1, dst, cc)) {
        ggml_cuda_log_mul_mat_route("Q8_WVSK", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_q8_wvsk(ctx, src0, src1, dst);
        return;
    }
    // AK-ASM-H1/H7: skinny-M Q8_0 split-K fast path (CDNA only, GGML_HIP_Q8_SKINNY=0 disables).
    if (ggml_cuda_q8_skinny_eligible(src0, src1, dst, cc)) {
        ggml_cuda_log_mul_mat_route("Q8_SKINNY", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_q8_skinny(ctx, src0, src1, dst);
        return;
    }
    // EXL3-LB1c-Q4K-MFMA: OPT-IN GGML_HIP_Q4_MF=1 streaming int8 MFMA path for Q4_K / Q5_K / IQ4_XS at
    // M = GGML_HIP_Q4_MF_MIN.._MAX (default 3..32, at most 1..32; CDNA2, K % 256 == 0, N % 64 == 0); everything else falls
    // through to MMVQ / MMQ.
    if (ggml_lever_enabled(GGML_LEVER_G12_Q4_MF_INT8_MFMA) && ggml_cuda_q4_mf_eligible(src0, src1, dst, cc)) {
        ggml_lever_record_fire(GGML_LEVER_G12_Q4_MF_INT8_MFMA, 0);
        ggml_cuda_log_mul_mat_route("Q4_MF", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_q4_mf(ctx, src1, dst);
        return;
    }
    if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_log_mul_mat_route("MMVQ", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_log_mul_mat_route("MMQ", src0, src1, dst, cc, ne11);
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    ggml_cuda_log_mul_mat_route("CUBLAS", src0, src1, dst, cc, ne11);
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// V141-MOE-EXPERT-GROUPING-CLEANROOM-1: gather each active expert's routed activation rows once into a contiguous
// slice, run the existing ggml_cuda_mul_mat dispatch (MMVQ/MMQ/MMF/cuBLAS) once per expert so its weights are
// streamed once for all rows sharing it, then scatter the results back to their exact (row, rank) slots
// (-1 slots read a zero row). Returns false -> caller continues on the unchanged default path.
static bool ggml_cuda_mul_mat_id_expert_grouped(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    namespace meg = ggml_moe_expert_group;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    meg::shape sh;
    sh.n_rows     = ne2;
    sh.n_used     = ids->ne[0];
    sh.n_experts  = ne02;
    sh.contiguous = ne03 == 1 && ne13 == 1 && ne3 == 1 && ids->type == GGML_TYPE_I32 &&
                    ids->nb[0] == sizeof(int32_t) && ids->nb[1] % sizeof(int32_t) == 0 && ids->ne[1] == ne2 &&
                    nb10 == sizeof(float) && nb0 == sizeof(float) && nb12 % nb11 == 0 && nb2 % nb1 == 0 &&
                    ggml_is_contiguous_rows(src0) && ne12 == ne2 && (ne11 == 1 || ne11 == sh.n_used);
    sh.type_supported = !ggml_cuda_q8ip_is_packed(src0) &&
                        (ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F16 ||
                         src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32);
    if (!meg::eligible(sh)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    static thread_local std::vector<int32_t> ids_host;
    static thread_local meg::plan            plan;
    static thread_local std::vector<int32_t> maps;

    const int64_t ids_stride = ids->nb[1] / sizeof(int32_t);
    ids_host.resize(size_t(ids_stride*(ne2 - 1) + sh.n_used));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ids_host.size()*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (!meg::build(plan, ids_host.data(), ne2, sh.n_used, ids_stride, ne02) || !plan.worthwhile()) {
        return false; // invalid ids or zero overlap (R == U): default path, no packing cost
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    ggml_cuda_log_mul_mat_route("MOE_EXPERT_GROUPED", src0, src1, dst, cc, ne2);
    meg::device_maps(plan, ne11, maps);

    const ggml_type type_src1_g = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const size_t ts_src1_g = ggml_type_size(type_src1_g);
    const size_t ts_dst_g  = sizeof(float);
    const int64_t R      = plan.R;
    const int64_t n_slot = ne2*sh.n_used;

    ggml_cuda_pool_alloc<int32_t> maps_dev(ctx.pool(), maps.size());
    ggml_cuda_pool_alloc<char>    src1_g(ctx.pool(), R*ne10*ts_src1_g);
    ggml_cuda_pool_alloc<char>    dst_g (ctx.pool(), (R + 1)*ne0*ts_dst_g); // + 1 zero row for -1 slots

    CUDA_CHECK(cudaMemcpyAsync(maps_dev.ptr, maps.data(), maps.size()*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    // the host maps are thread_local scratch reused next call: wait until the upload has consumed them
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int32_t * gather  = maps_dev.ptr;
    const int32_t * scatter = maps_dev.ptr + R;

    get_rows_cuda(src1->data, src1->type, gather, src1_g.ptr, type_src1_g,
        ne10, nb11, nb12, nb13,
        R, 1, 1, sizeof(int32_t), R*sizeof(int32_t), R*sizeof(int32_t),
        ne10*ts_src1_g, R*ne10*ts_src1_g, R*ne10*ts_src1_g, stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemsetAsync(dst_g.ptr + R*ne0*ts_dst_g, 0, ne0*ts_dst_g, stream));

    for (int64_t u = 0; u < plan.U; ++u) {
        const int64_t e     = plan.expert_ids[u];
        const int64_t begin = plan.expert_offsets[u];
        const int64_t n     = plan.expert_offsets[u + 1] - begin;

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0];
        src0_slice.data     = (char *) src0->data + e*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_g;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = n;
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_g;
        src1_slice.nb[1]  = ne10*ts_src1_g;
        src1_slice.nb[2]  = n*src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.nb[2];
        src1_slice.data   = src1_g.ptr + begin*ne10*ts_src1_g;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = GGML_TYPE_F32;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = n;
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_g;
        dst_slice.nb[1]  = ne0*ts_dst_g;
        dst_slice.nb[2]  = n*dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.nb[2];
        dst_slice.data   = dst_g.ptr + begin*ne0*ts_dst_g;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());
    }

    get_rows_cuda(dst_g.ptr, GGML_TYPE_F32, scatter, dst->data, dst->type,
        ne0, ne0*ts_dst_g, (R + 1)*ne0*ts_dst_g, (R + 1)*ne0*ts_dst_g,
        n_slot, 1, 1, sizeof(int32_t), n_slot*sizeof(int32_t), n_slot*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_type_is_exl3(dst->src[0]->type)) {
        ggml_cuda_exl3_mul_mat(ctx, dst);
        return;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    // CAFE-7 (P4): opt-in (GGML_CUDA_CAFE7_MXFP4_EXACT=1) route-pinned exact MXFP4 expert matmul; off by default.
    // Reads the routed expert rows straight from packed MXFP4 via ids on device (no host sync, graph-safe).
    if (ggml_cuda_cafe7_mxfp4_exact_applies(src0, src1, ids, dst)) {
        ggml_cuda_cafe7_mxfp4_exact_mul_mat(ctx, src0, src1, ids, dst);
        return;
    }

    // V141-MOE-EXPERT-GROUPING-CLEANROOM-1: opt-in only; with the lever at 0 this is a single cached-bool branch.
    if (ggml_cuda_moe_expert_grouping_claims(dst) && ggml_cuda_mul_mat_id_expert_grouped(ctx, dst)) {
        return;
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
#if defined(GGML_USE_HIP)
        if (ggml_cuda_q4_moe_w40_eligible(src0, src1, ids, dst, nullptr, cc) ||
                ggml_cuda_q38fn_w41_eligible(src0, src1, ids, dst, nullptr, cc) ||
                ggml_cuda_q4_moe_w39_eligible(src0, src1, ids, dst, nullptr, cc)) {
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
            return;
        }
        // MMID-Q8-PAIR: persistent wave64 Q8_0 MoE MUL_MAT_ID for n_tokens <= 16 ONLY (n > 16 / prefill untouched).
        if (ggml_cuda_q8_moe_pair_try(ctx, src0, src1, ids, dst, nullptr)) {
            ggml_cuda_log_mul_mat_route("Q8_MOE_PAIR", src0, src1, dst, cc, ne2);
            return;
        }
        // INK2-V3 CDNA2 Expert-Grouped Packed-Tail Compact WPR MUL_MAT_ID (GGML_HIP_MMID_COMPACT_WPR):
        // Default ON for B in [9, 32] (=2 enables [4, 32], =0 reverts cleanly to V2).
        if (ne03 == 1 && ne13 == 1 && ne3 == 1 &&
            ggml_cuda_mmid_compact_wpr_applies(src0->type, ne00, ne02, ne2, cc)) {
            ggml_cuda_log_mul_mat_route("MMVQ_MMID_COMPACT_WPR", src0, src1, dst, cc, ne2);
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
            return;
        }
#endif
        // AK-MMID-SPLIT16: only for ne2 in 9..16 with GGML_CUDA_MMVQ_MOE_SPLIT16=1; ne2 <= 8 dispatch below is the original.
        if (ne2 > MMVQ_MAX_BATCH_SIZE && ne2 <= MMVQ_MOE_SPLIT16_MAX_BATCH && ggml_is_quantized(src0->type) &&
                ggml_cuda_mmvq_moe_split16_enabled() && ggml_cuda_mmvq_mmid_effective_max_batch(src0->type, cc) >= ne2) {
            ggml_cuda_log_mul_mat_route("MMVQ_MMID_SPLIT16", src0, src1, dst, cc, ne2);
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
            return;
        }
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    // CH-9: mul_mat_id was previously UNINSTRUMENTED, so on a MoE model
                    // every expert matmul was invisible to GGML_CUDA_LOG_MMVQ_ROUTE and
                    // DF2-6 captured zero route lines on all four arms. The batch width
                    // that selects a route here is ne2 (the expert-batch dimension), not
                    // ne11, so it is ne2 that is reported.
                    ggml_cuda_log_mul_mat_route("MMVQ_MMID", src0, src1, dst, cc, ne2);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                // MMVF-MMID-EVEN-NE00 (intake-2865): MMVF reads src0 in pairs (half2/nv_bfloat162/float2), so it
                // needs an even ne00, a contiguous row and pair-aligned strides; otherwise mmvf.cu asserts. Same
                // layout test as ggml_cuda_should_use_mmvf and upstream ggml_cuda_mul_mat_id_use_mmvf_float.
                bool mmvf_layout_ok = src0->ne[0] % 2 == 0 && src0->nb[0] == ggml_type_size(src0->type);
                for (int i = 1; i < GGML_MAX_DIMS; ++i) {
                    mmvf_layout_ok = mmvf_layout_ok && src0->nb[i] % (2*ggml_type_size(src0->type)) == 0;
                }
                if (GGML_CUDA_CC_IS_AMD(cc) && mmvf_layout_ok) {
                    ggml_cuda_log_mul_mat_route("MMVF_MMID", src0, src1, dst, cc, ne2);
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_log_mul_mat_route("MMQ_MMID", src0, src1, dst, cc, ne12);
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_log_mul_mat_route("MMF_MMID", src0, src1, dst, cc, src1->ne[2]);
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }
    ggml_cuda_log_mul_mat_route("CUBLAS_MMID", src0, src1, dst, cc, ne2);

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    // TODO: add asserts to verify this. should work with CUDA, HIP, etc.
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                if (expert_to_use < 0) {
                    continue; // negative ids select no expert: the output row is zero
                }
                assert(expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    break;
                }
            }
        }
    }
    const int64_t ne_valid = ids_to_sorted_host.size();
    if (ne_valid == 0) {
        CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
        return;
    }
    // unassigned slots gather from a single zeroed row placed right after the valid ones
    for (int32_t & id : ids_from_sorted_host) {
        if (id < 0) {
            id = ne_valid;
        }
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), (ne_valid + ne_get_rows)*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + ne_valid;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_valid, 1, 1, sizeof(int32_t), ne_valid*sizeof(int32_t), ne_valid*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_valid*ne10*ts_src1_sorted, ne_valid*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    if (ne_valid < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_valid*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward_impl(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst);

#if defined(GGML_USE_HIP)
static bool ggml_cuda_i8pc_f16_direct_in_buffer(const ggml_tensor * tensor, ggml_backend_buffer_type_t buft) {
    if (!tensor->buffer || ggml_backend_buffer_get_type(tensor->buffer) != buft ||
            !tensor->data || (uintptr_t) tensor->data % 16 != 0 ||
            tensor->view_src || tensor->view_offs != 0 || !ggml_is_contiguous(tensor) ||
            tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }
    const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(tensor->buffer);
    const uintptr_t data = (uintptr_t) tensor->data;
    const size_t size = ggml_backend_buffer_get_size(tensor->buffer);
    return data >= base && data - base <= size && ggml_nbytes(tensor) <= size - (data - base);
}

static bool ggml_cuda_i8pc_f16_direct_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t lhs = (uintptr_t) a->data;
    const uintptr_t rhs = (uintptr_t) b->data;
    return lhs <= rhs ? rhs - lhs < ggml_nbytes(a) : lhs - rhs < ggml_nbytes(b);
}

static bool ggml_cuda_try_i8pc_f16_direct(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // Wave 32A: opt-in AITER i8gemm asm (GGML_HIP_I8GEMM_ASM=1) ahead of the f16 staging; covers n >= MIN_M (33).
    if (ggml_cuda_try_i8gemm_asm(ctx, dst)) {
        return true;
    }
    static const bool enabled = [] {
        const char * env = getenv("GGML_HIP_I8PC_F16_DIRECT");
        if (env && *env) {
            return strcmp(env, "0") != 0;
        }
        return ggml_c27r6_default_hip_i8pc(getenv("GGML_HIP_I8PC"));
    }();
    if (!enabled || dst->op != GGML_OP_MUL_MAT || ctx.curr_stream_no != 0) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (!src0 || !src1 || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(dst, 0) != GGML_PREC_DEFAULT || ggml_get_op_params_i32(dst, 1) != 0 ||
            getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE") || !ggml_cuda_h20_enabled() ||
            std::any_of(dst->src + 2, dst->src + GGML_MAX_SRC, [](const ggml_tensor * src) { return src != nullptr; })) {
        return false;
    }

    const int64_t k = src0->ne[0];
    const int64_t m = src0->ne[1];
    const int64_t n = src1->ne[1];
    if ((k != 5120 && k != 6144 && k != 17408) || m <= 0 || m > INT_MAX || m % 64 != 0 ||
            n < 129 || src1->ne[0] != k || dst->ne[0] != m || dst->ne[1] != n) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != GGML_CUDA_CC_CDNA2 || ggml_cuda_get_device() != ctx.device || !fast_fp16_hardware_available(cc)) {
        return false;
    }
    const auto buft = ggml_backend_cuda_buffer_type(ctx.device);
    if (!ggml_cuda_i8pc_f16_direct_in_buffer(src0, buft) ||
            !ggml_cuda_i8pc_f16_direct_in_buffer(src1, buft) ||
            !ggml_cuda_i8pc_f16_direct_in_buffer(dst, buft) ||
            ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_cuda_q8pc_is_registered_base(src0) ||
            ggml_cuda_i8pc_f16_direct_overlap(src0, src1) ||
            ggml_cuda_i8pc_f16_direct_overlap(src0, dst) ||
            ggml_cuda_i8pc_f16_direct_overlap(src1, dst)) {
        return false;
    }

    // Check the natural Q8_0 selector. Floating paths and packed small-width readers cannot take these operands.
    if (ggml_cuda_q8_mf_eligible(src0, src1, dst, cc) || ggml_cuda_q8_wvsk_eligible(src0, src1, dst, cc) ||
            ggml_cuda_q8_skinny_eligible(src0, src1, dst, cc) || ggml_cuda_should_use_mmvq(src0->type, cc, n) ||
            ggml_cuda_should_use_mmq(src0->type, cc, n, 0)) {
        return false;
    }
    const cudaStream_t stream = ctx.stream();

    // Conversion and BLAS use the same stream and capture-aware pool as legacy staging.
    ggml_cuda_pool_alloc<half> weights(ctx.pool(), k*m);
    if ((uintptr_t) weights.get() % 16 != 0) {
        return false;
    }
    ggml_cuda_q8pc_convert_f16(src0->data, weights.get(), m, k, stream);
    ggml_tensor staged = {};
    staged.type = GGML_TYPE_F16;
    staged.data = weights.get();
    staged.ne[0] = k;
    staged.ne[1] = m;
    staged.ne[2] = staged.ne[3] = 1;
    staged.nb[0] = sizeof(half);
    staged.nb[1] = k*staged.nb[0];
    staged.nb[2] = staged.nb[3] = m*staged.nb[1];
    ggml_cuda_log_mul_mat_route("CUBLAS_I8PC_F16_DIRECT", src0, src1, dst, cc, n);
    if (ggml_cuda_log_mmvq_route_enabled()) {
        hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
        CUDA_CHECK(hipStreamIsCapturing(stream, &capture));
        if (capture == hipStreamCaptureStatusActive) {
            GGML_LOG_INFO("GGML_HIP_I8PC_F16_DIRECT_CAPTURE src0=%s dst=%s ne11=%" PRId64 "\n", src0->name, dst->name, n);
        }
    }
    ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, &staged, src1, dst);
    return true;
}
#endif

// DTREE-0-Q8MF-REPACK-INPLACE: ops other than the V3 MUL_MAT read a transient natural copy of an in-place packed weight
static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    if (!ggml_cuda_q8ip_any()) {
        return ggml_cuda_compute_forward_impl(ctx, dst);
    }
#if defined(GGML_USE_HIP)
    if (ggml_cuda_try_i8pc_f16_direct(ctx, dst)) {
        return true;
    }
#endif
    ggml_cuda_q8ip_subst s;
    ggml_cuda_q8ip_substitute(ctx, dst, s);
    const bool ok = ggml_cuda_compute_forward_impl(ctx, dst);
    ggml_cuda_q8ip_restore(dst, s);
    return ok;
}

static bool ggml_cuda_compute_forward_impl(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_MEAN_D1:
            ggml_cuda_op_mean_d1(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_ssm_conv_stats_add(GGML_CUDA_SSM_CONV_STAT_MISS);   // unfused execution
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            // AK-ASM-H12: QSA top-k masked FA -> fused sparse gather + attention (GGML_CUDA_QSA_SPARSE=0 disables)
            if (!ggml_cuda_qsa_sparse_try(ctx, dst)) {
                ggml_cuda_flash_attn_ext(ctx, dst);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_q8ip_before_write(tensor, offset, size, cuda_ctx->stream());
#if defined(GGML_USE_HIP)
    if (ggml_cuda_moe_staged_h2d_enabled() &&
            ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            strncmp(tensor->name, "moe_cache.", 10) == 0) {
        for (size_t pos = 0; pos < size;) {
            const size_t chunk = std::min(size - pos, ggml_cuda_staged_h2d_dev::MOE_RING_BYTES);
            void * dst = (char *) tensor->data + offset + pos;
            const void * src = (const char *) data + pos;
            if (!ggml_cuda_staged_h2d_copy_on_stream(cuda_ctx->device, cuda_ctx->stream(), dst, src, chunk, true)) {
                CUDA_CHECK(cudaMemcpyAsync(dst, src, chunk, cudaMemcpyHostToDevice, cuda_ctx->stream()));
            }
            pos += chunk;
        }
    } else
#endif
    {
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
    }
    ggml_cuda_q8ip_after_write(tensor, offset, size, ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
        cuda_ctx->stream());
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    if (ggml_cuda_q8ip_is_packed(tensor->view_src ? tensor->view_src : tensor)) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        ggml_cuda_q8ip_get(tensor, data, offset, size);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    // WAVE 19C-1: fast pinned-ring async H2D directly on cuda_ctx_dst->stream() for small CPU->GPU copies
    // (eliminates 10-13 blocking hipStreamSynchronize roundtrips per decode token in sched_compute_splits).
    if (!ggml_backend_is_cuda(backend_src) && ggml_backend_is_cuda(backend_dst) &&
        ggml_backend_buffer_is_host(buf_src) && ggml_backend_buffer_is_cuda(buf_dst) &&
        ggml_backend_buffer_get_usage(buf_dst) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_q8w8_invalidate(dst->data, ggml_nbytes(dst));
        if (!(ggml_cuda_q8ip_any() && ggml_cuda_q8ip_is_packed(dst->view_src ? dst->view_src : dst))) {
            ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;
            ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;
            if (cuda_ctx_dst->device == buf_ctx_dst->device) {
                if (backend_src != nullptr) {
                    ggml_backend_synchronize(backend_src);
                }
                if (ggml_cuda_staged_h2d_copy_on_stream(
                        cuda_ctx_dst->device, cuda_ctx_dst->stream(), dst->data, src->data, ggml_nbytes(src))) {
                    return true;
                }
            }
        }
        return false;
    }

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }
    ggml_cuda_q8w8_invalidate(dst->data, ggml_nbytes(dst));   // Q8W8 design 5 packed-copy cache

    if (ggml_cuda_q8ip_any() && (ggml_cuda_q8ip_is_packed(src->view_src ? src->view_src : src) ||
                                 ggml_cuda_q8ip_is_packed(dst->view_src ? dst->view_src : dst))) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(ggml_cuda_stream_wait_event_capture_safe(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH
// GGML_CUDA_GRAPH_MEMLOG=1: log the device's free memory around every graph capture/instantiate/update/release, so a probe
// can attribute VRAM growth to the step that causes it (GPU-LEAK-1c). Whole-device numbers: meaningful on an exclusive card.
static bool ggml_cuda_graph_memlog_enabled() {
    static const bool enabled = getenv("GGML_CUDA_GRAPH_MEMLOG") != nullptr;
    return enabled;
}

static void ggml_cuda_graph_memlog(const char * what, size_t * prev_free) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const double delta_mib = *prev_free ? ((double) *prev_free - (double) free_b) / 1048576.0 : 0.0;
    GGML_LOG_INFO("%s: GRAPH_MEMLOG %-12s used=%.1f MiB (d=%+.1f MiB vs previous mark)\n", __func__, what,
                  (double) (total_b - free_b) / 1048576.0, delta_mib);
    *prev_free = free_b;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // AK-ASM-H5-PORT: a FLASH_ATTN_EXT node that may take the gfx90a asm/CK fast path is captured only when its
        // host-side decisions can be made before capture (ggml_cuda_fattn_asm_gfx90a_graph_prepass: KQ mask is a graph
        // input, code objects loaded). With GGML_HIP_FA_ASM_GRAPH=0, or a mask computed inside the graph, such a graph
        // is never captured (the pre-T0 behaviour).
        if (node->op == GGML_OP_FLASH_ATTN_EXT &&
            ggml_cuda_fattn_asm_gfx90a_may_apply(dev, node)) {
            use_cuda_graph = false;
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to FLASH_ATTN_EXT gfx90a asm fast path\n", __func__);
#endif
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const ggml_tensor * src0 = node->src[0];
            const ggml_tensor * src1 = node->src[1];
            // AK-MMID-SPLIT16: the raised MMVQ cap applies only to ne2 > 8 (ne2 <= 8 keeps the original cap).
            const int mmvq_mmid_max = node->ne[2] > MMVQ_MAX_BATCH_SIZE ?
                ggml_cuda_mmvq_mmid_effective_max_batch(src0->type, cc) : get_mmvq_mmid_max_batch(src0->type, cc);
            const int hip_graph_max = ggml_cuda_mmid_graph_detail::hip_graph_mmid_max_ne2();
#if defined(GGML_USE_HIP)
            const bool compact_wpr_ok = src0->ne[3] == 1 && src1->ne[3] == 1 && node->ne[3] == 1 &&
                src1->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                node->ne[2] <= hip_graph_max &&
                ggml_cuda_mmid_compact_wpr_applies(src0->type, src0->ne[0], src0->ne[2], node->ne[2], cc);
#else
            const bool compact_wpr_ok = false;
#endif
            const bool mmq_ok = ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/ src0->ne[2]);
            // CAFE-7: the opt-in exact MXFP4 MUL_MAT_ID path never synchronizes the stream, so it stays graph-capturable.
            const bool cafe7_ok = ggml_cuda_cafe7_mxfp4_exact_applies(src0, src1, node->src[2], node);
            // Wave 41 down never synchronizes the stream either.
            const bool w41_ok = ggml_cuda_q38fn_w41_eligible(src0, src1, node->src[2], node, nullptr, cc);
            // V141-MOE-EXPERT-GROUPING-CLEANROOM-1: the opt-in grouped path reads ids on the host (stream sync).
            const bool moe_grouping_sync = ggml_cuda_moe_expert_grouping_claims(node);
            if (moe_grouping_sync || (!cafe7_ok && !w41_ok && !compact_wpr_ok && !ggml_cuda_mmid_graph_detail::mmid_is_graph_compatible(
                    src0->type, src1->type, node->type, node->ne[2], mmvq_mmid_max, mmq_ok, hip_graph_max))) {
                // CUBLAS_MMID or unsupported type/batch would synchronize the stream, so disable CUDA/HIP graphs.
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported MUL_MAT_ID node (ne2=%lld, mmvq_max=%d, graph_max=%d, mmq=%d)\n",
                        __func__, (long long) node->ne[2], mmvq_mmid_max, hip_graph_max, (int) mmq_ok);
#endif
            } else if (node->ne[2] > mmvq_mmid_max) {
                static std::atomic<bool> logged_mmid_graph_cap{false};
                if (!logged_mmid_graph_cap.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_INFO("ggml-cuda: INK2-HIP-GRAPH-MMID-CAP-V3 allowing graphed MMQ_MMID (ne2=%lld, mmvq_max=%d, GGML_HIP_GRAPH_MMID_MAX_NE2=%d, type=%s)\n",
                            (long long) node->ne[2], mmvq_mmid_max, hip_graph_max, ggml_type_name(src0->type));
                }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output.
    // [DTREE-ROUND-OVERHEAD] tree walks (src[6] = parent) fuse too: the tree kernel's parent-snapshot reloads read
    // slot (n_tokens-1-p) through the same state pointer + slot stride it wrote with, so pointing it at the cache
    // keeps the reload exact and drops the W x D snapshot cpy (48 x 48 MiB D2D blits per 27B T16 round).
    // GGML_HIP_GDN_TREE_FUSE=0 restores the unfused tree path.
    static const bool tree_fuse = [] {
        const char * e = getenv("GGML_HIP_GDN_TREE_FUSE");
        return e == nullptr || atoi(e) != 0;
    }();
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_op_params_i32(gdn, 1) > 0 ||
        (gdn->src[6] != nullptr && !tree_fuse)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    if (K <= 1) {
        return 0;
    }
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_eps        = false;
    args.scale           = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        // check RESHAPE->SUM_ROWS->(CLAMP | SCALE(scale=1, bias>0))->DIV->RESHAPE
        args.norm = true;
        for (const ggml_op op : { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS }) {
            if (node_idx < n_nodes && nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        if (node_idx < n_nodes && nodes[node_idx]->src[0] == nodes[node_idx - 1] &&
            (nodes[node_idx]->op == GGML_OP_CLAMP ||
             (nodes[node_idx]->op == GGML_OP_SCALE &&
              ggml_get_op_params_f32(nodes[node_idx], 0) == 1.0f &&
              ggml_get_op_params_f32(nodes[node_idx], 1) > 0.0f))) {
            args.norm_eps = (nodes[node_idx]->op == GGML_OP_SCALE);
            node_idx++;
        } else {
            args.norm = false;
            return true;
        }

        // DIV <- (CLAMP|SCALE), RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm     = false;
            args.norm_eps = false;
            return true;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm     = false;
            args.norm_eps = false;
            return true;
        }

        node_idx++;
    }

    // AK-ASM-H11 r2: the norm chain can end the graph (test-backend-ops perf/eval of TOPK_MOE with norm and no scale):
    // nodes[n_nodes] is past the last node (NULL -> SIGSEGV on the next line before this check)
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1] &&
        ggml_get_op_params_f32(nodes[node_idx], 1) == 0.0f) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // exception for topk-moe, as each row is read entirely before writing
    if (ggml_nrows(cgraph->nodes[node_idx]) == 1 && is_topk_moe) {
        return true;
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// C16-TOPK-STAGE (GGML_HIP_TOPK_MOE_STAGE=1, default off): multi-row topk-moe fusion with staged logits.
// For nrows > 1 the memory-range check above rejects the fusion whenever the allocator placed an output
// (ids / weights) over the router logits, which is the common case in a verify ubatch: the unfused chain
// (soft_max, argsort, get_rows, sum_rows, clamp, div) then runs as 6 launches per MoE layer. When the logits
// are the ONLY overlapping non-elided src, copying them to a pool scratch buffer first makes the fused kernel
// race-free (it reads only the scratch), at the cost of one small D2D copy.
// WAVE 20B (GGML_HIP_SHEXP_GATE_FUSE=1): 4-op shared-expert tail fusion for Qwen3.5/3.6 MoE on CDNA2.
// Fuses MUL_MAT(w_shexp[E,1], x[E,T]) -> SIGMOID -> MUL(shexp_out[E,T]) -> ADD(moe_out[E,T]) into
// 1 single 1-CTA-per-token launch (~4.5 us vs 18.4 us across 4 launches; -120 launches/tok on 35B-A3B).
#if defined(GGML_USE_HIP)
static bool ggml_cuda_shexp_gate_fuse_enabled() {
    static const bool on = []() {
        const char * v = getenv("GGML_HIP_SHEXP_GATE_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

__launch_bounds__(256, 4)
static __global__ void k_shexp_gate_mul_add_f32(
        const float * __restrict__ w,
        const float * __restrict__ x,
        const float * __restrict__ shexp_out,
        const float * __restrict__ moe_out,
        float * __restrict__       dst,
        const int                  E) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ float s_w[4];
    const int     t    = (int) blockIdx.x;
    const int     tid  = (int) threadIdx.x;
    const int     warp = tid >> 6;
    const int     lane = tid & 63;
    const int     E4   = E >> 2;
    const int64_t off  = (int64_t) t * E;

    const float4 * w4 = (const float4 *) w;
    const float4 * x4 = (const float4 *) (x + off);
    float acc = 0.0f;
    for (int e4 = tid; e4 < E4; e4 += 256) {
        const float4 wv = w4[e4];
        const float4 xv = x4[e4];
        acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    acc = warp_reduce_sum<64, true>(acc);
    if (lane == 0) {
        s_w[warp] = acc;
    }
    __syncthreads();

    const float dot  = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const float gate = 1.0f / (1.0f + expf(-dot));

    const float4 * s4 = (const float4 *) (shexp_out + off);
    const float4 * m4 = (const float4 *) (moe_out   + off);
    float4       * d4 = (float4 *)       (dst       + off);
    for (int e4 = tid; e4 < E4; e4 += 256) {
        const float4 sv = s4[e4];
        const float4 mv = m4[e4];
        d4[e4] = make_float4(
            fmaf(sv.x, gate, mv.x),
            fmaf(sv.y, gate, mv.y),
            fmaf(sv.z, gate, mv.z),
            fmaf(sv.w, gate, mv.w));
    }
#else
    GGML_UNUSED_VARS(w, x, shexp_out, moe_out, dst, E);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_cuda_shexp_norm_fuse_enabled() {
    static const bool on = []() {
        const char * v = getenv("GGML_HIP_SHEXP_NORM_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

__launch_bounds__(512, 2)
static __global__ void k_shexp_gate_add_rms_norm_mul_f32(
        const float * __restrict__ w,
        const float * __restrict__ x,
        const float * __restrict__ shexp_out,
        const float * __restrict__ moe_out,
        const float * __restrict__ residual,
        const float * __restrict__ norm_w,
        float * __restrict__       dst_res,
        float * __restrict__       dst_norm,
        const int                  E,
        const float                eps) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ float s_w[8];
    const int     t    = (int) blockIdx.x;
    const int     tid  = (int) threadIdx.x;
    const int     warp = tid >> 6;
    const int     lane = tid & 63;
    const int     E4   = E >> 2;
    const int64_t off  = (int64_t) t * E;

    const float4 * w4  = (const float4 *) w;
    const float4 * x4  = (const float4 *) (x + off);
    const float4 * s4  = (const float4 *) (shexp_out + off);
    const float4 * m4  = (const float4 *) (moe_out   + off);
    const float4 * r4  = (const float4 *) (residual  + off);
    const float4 * nw4 = (const float4 *) norm_w;
    float4       * dr4 = (float4 *)       (dst_res   + off);
    float4       * dn4 = (float4 *)       (dst_norm  + off);

    if (E4 <= 512) {
        float acc = 0.0f;
        float4 sv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 rv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 nw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < E4) {
            const float4 wv = w4[tid];
            const float4 xv = x4[tid];
            sv = s4[tid];
            mv = m4[tid];
            rv = r4[tid];
            nw = nw4[tid];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));
        }
        acc = warp_reduce_sum<64, true>(acc);
        if (lane == 0) {
            s_w[warp] = acc;
        }
        __syncthreads();

        const float dot  = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
        const float gate = 1.0f / (1.0f + expf(-dot));

        float4 reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float  ss  = 0.0f;
        if (tid < E4) {
            reg.x = rv.x + fmaf(sv.x, gate, mv.x);
            reg.y = rv.y + fmaf(sv.y, gate, mv.y);
            reg.z = rv.z + fmaf(sv.z, gate, mv.z);
            reg.w = rv.w + fmaf(sv.w, gate, mv.w);
            dr4[tid] = reg;
            ss = fmaf(reg.x, reg.x, fmaf(reg.y, reg.y, fmaf(reg.z, reg.z, reg.w * reg.w)));
        }
        ss = warp_reduce_sum<64, true>(ss);
        __syncthreads();
        if (lane == 0) {
            s_w[warp] = ss;
        }
        __syncthreads();
        const float sum_sq = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
        const float scale  = rsqrtf(sum_sq / (float) E + eps);
        if (tid < E4) {
            dn4[tid] = make_float4(scale * reg.x * nw.x, scale * reg.y * nw.y, scale * reg.z * nw.z, scale * reg.w * nw.w);
        }
    } else {
        float acc = 0.0f;
        for (int e4 = tid; e4 < E4; e4 += 512) {
            const float4 wv = w4[e4];
            const float4 xv = x4[e4];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = warp_reduce_sum<64, true>(acc);
        if (lane == 0) {
            s_w[warp] = acc;
        }
        __syncthreads();
        const float dot  = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
        const float gate = 1.0f / (1.0f + expf(-dot));

        float ss = 0.0f;
        for (int e4 = tid; e4 < E4; e4 += 512) {
            const float4 sv = s4[e4];
            const float4 mv = m4[e4];
            const float4 rv = r4[e4];
            const float4 outv = make_float4(
                rv.x + fmaf(sv.x, gate, mv.x),
                rv.y + fmaf(sv.y, gate, mv.y),
                rv.z + fmaf(sv.z, gate, mv.z),
                rv.w + fmaf(sv.w, gate, mv.w));
            dr4[e4] = outv;
            ss = fmaf(outv.x, outv.x, fmaf(outv.y, outv.y, fmaf(outv.z, outv.z, fmaf(outv.w, outv.w, ss))));
        }
        ss = warp_reduce_sum<64, true>(ss);
        __syncthreads();
        if (lane == 0) {
            s_w[warp] = ss;
        }
        __syncthreads();
        const float sum_sq = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
        const float scale  = rsqrtf(sum_sq / (float) E + eps);
        for (int e4 = tid; e4 < E4; e4 += 512) {
            const float4 outv = dr4[e4];
            const float4 nw   = nw4[e4];
            dn4[e4] = make_float4(scale * outv.x * nw.x, scale * outv.y * nw.y, scale * outv.z * nw.z, scale * outv.w * nw.w);
        }
    }
#else
    GGML_UNUSED_VARS(w, x, shexp_out, moe_out, residual, norm_w, dst_res, dst_norm, E, eps);
    NO_DEVICE_CODE;
#endif
}

static bool ggml_cuda_moe_shexp_norm_fuse_enabled() {
    static const bool on = []() {
        const char * v = getenv("GGML_HIP_MOE_SHEXP_NORM_FUSE");
        return v == nullptr || atoi(v) != 0;
    }();
    return on;
}

__launch_bounds__(512, 2)
static __global__ void k_moe_red_shexp_add_rms_norm_mul_f32(
        const float * __restrict__ experts,
        const float * __restrict__ expert_scale,
        const float * __restrict__ weights,
        const float * __restrict__ w,
        const float * __restrict__ x,
        const float * __restrict__ shexp_out,
        const float * __restrict__ residual,
        const float * __restrict__ norm_w,
        float * __restrict__       dst_res,
        float * __restrict__       dst_norm,
        const int                  E,
        const int                  n_expert_used,
        const float                eps,
        int32_t * __restrict__     aq = nullptr,
        float * __restrict__       ad = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(CDNA2)
    __shared__ float s_w[8];
    const int     t    = (int) blockIdx.x;
    const int     tid  = (int) threadIdx.x;
    const int     warp = tid >> 6;
    const int     lane = tid & 63;
    const int     E4   = E >> 2;
    const int64_t off  = (int64_t) t * E;
    const uint64_t first_row = (uint64_t) t * (uint64_t) n_expert_used;

    const float4 * exp4 = (const float4 *) experts;
    const float4 * w4   = (const float4 *) w;
    const float4 * x4   = (const float4 *) (x + off);
    const float4 * s4   = (const float4 *) (shexp_out + off);
    const float4 * r4   = (const float4 *) (residual  + off);
    const float4 * nw4  = (const float4 *) norm_w;
    float4       * dr4  = (float4 *)       (dst_res   + off);
    float4       * dn4  = (float4 *)       (dst_norm  + off);

    if (E4 <= 512) {
        float  acc = 0.0f;
        float4 sv  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 mv  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 rv  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 nw  = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < E4) {
            const float4 wv = w4[tid];
            const float4 xv = x4[tid];
            sv = s4[tid];
            rv = r4[tid];
            nw = nw4[tid];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, wv.w * xv.w)));

            const float  s0  = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
            const float  ew0 = weights[first_row];
            const float4 e0  = exp4[first_row * (uint64_t) E4 + (uint64_t) tid];
            mv.x = (e0.x * s0) * ew0;
            mv.y = (e0.y * s0) * ew0;
            mv.z = (e0.z * s0) * ew0;
            mv.w = (e0.w * s0) * ew0;
            for (int ex = 1; ex < n_expert_used; ++ex) {
                const uint64_t row = first_row + (uint64_t) ex;
                const float    sc  = expert_scale != nullptr ? expert_scale[row] : 1.0f;
                const float    ew  = weights[row];
                const float4   ev  = exp4[row * (uint64_t) E4 + (uint64_t) tid];
                mv.x += (ev.x * sc) * ew;
                mv.y += (ev.y * sc) * ew;
                mv.z += (ev.z * sc) * ew;
                mv.w += (ev.w * sc) * ew;
            }
        }
        acc = warp_reduce_sum<64, true>(acc);
        if (lane == 0) {
            s_w[warp] = acc;
        }
        __syncthreads();

        const float dot  = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
        const float gate = 1.0f / (1.0f + expf(-dot));

        float4 reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float  ss  = 0.0f;
        if (tid < E4) {
            reg.x = rv.x + fmaf(sv.x, gate, mv.x);
            reg.y = rv.y + fmaf(sv.y, gate, mv.y);
            reg.z = rv.z + fmaf(sv.z, gate, mv.z);
            reg.w = rv.w + fmaf(sv.w, gate, mv.w);
            dr4[tid] = reg;
            ss = fmaf(reg.x, reg.x, fmaf(reg.y, reg.y, fmaf(reg.z, reg.z, reg.w * reg.w)));
        }
        ss = warp_reduce_sum<64, true>(ss);
        __syncthreads();
        if (lane == 0) {
            s_w[warp] = ss;
        }
        __syncthreads();
        const float sum_sq = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
        const float scale  = rsqrtf(sum_sq / (float) E + eps);
        if (tid < E4) {
            const float4 yv = make_float4(scale * reg.x * nw.x, scale * reg.y * nw.y, scale * reg.z * nw.z, scale * reg.w * nw.w);
            dn4[tid] = yv;
            if (aq != nullptr && t == 0) {
                float amax = fmaxf(fmaxf(fabsf(yv.x), fabsf(yv.y)), fmaxf(fabsf(yv.z), fabsf(yv.w)));
                asm volatile(
                    "s_nop 2\n\t"
                    "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
                    "s_nop 2\n\t"
                    "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:0\n\t"
                    "s_nop 2\n\t"
                    "v_max_f32_dpp %0, %0, %0 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:0"
                    : "+v"(amax));
                const float d     = amax * (1.0f / 127.0f);
                const float d_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const bool  ok_d  = (d > 0.0f) && isfinite(d) && isfinite(d_inv);
                int32_t q4 = 0;
                if (ok_d) {
                    const uint32_t b0 = (uint32_t) (int8_t) (int) rintf(yv.x * d_inv) & 0xffu;
                    const uint32_t b1 = (uint32_t) (int8_t) (int) rintf(yv.y * d_inv) & 0xffu;
                    const uint32_t b2 = (uint32_t) (int8_t) (int) rintf(yv.z * d_inv) & 0xffu;
                    const uint32_t b3 = (uint32_t) (int8_t) (int) rintf(yv.w * d_inv) & 0xffu;
                    q4 = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                }
                const int bl = tid >> 3;
                const int i4 = tid & 7;
                aq[bl * 8 + i4] = q4;
                if (i4 == 0) {
                    ad[bl] = ok_d ? d : 0.0f;
                }
            }
        }
    } else {
        float acc = 0.0f;
        for (int e4 = tid; e4 < E4; e4 += 512) {
            const float4 wv = w4[e4];
            const float4 xv = x4[e4];
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = warp_reduce_sum<64, true>(acc);
        if (lane == 0) {
            s_w[warp] = acc;
        }
        __syncthreads();
        const float dot  = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
        const float gate = 1.0f / (1.0f + expf(-dot));

        float ss = 0.0f;
        for (int e4 = tid; e4 < E4; e4 += 512) {
            const float  s0  = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
            const float  ew0 = weights[first_row];
            const float4 e0  = exp4[first_row * (uint64_t) E4 + (uint64_t) e4];
            float4 mv = make_float4((e0.x * s0) * ew0, (e0.y * s0) * ew0, (e0.z * s0) * ew0, (e0.w * s0) * ew0);
            for (int ex = 1; ex < n_expert_used; ++ex) {
                const uint64_t row = first_row + (uint64_t) ex;
                const float    sc  = expert_scale != nullptr ? expert_scale[row] : 1.0f;
                const float    ew  = weights[row];
                const float4   ev  = exp4[row * (uint64_t) E4 + (uint64_t) e4];
                mv.x += (ev.x * sc) * ew;
                mv.y += (ev.y * sc) * ew;
                mv.z += (ev.z * sc) * ew;
                mv.w += (ev.w * sc) * ew;
            }
            const float4 sv = s4[e4];
            const float4 rv = r4[e4];
            const float4 outv = make_float4(
                rv.x + fmaf(sv.x, gate, mv.x),
                rv.y + fmaf(sv.y, gate, mv.y),
                rv.z + fmaf(sv.z, gate, mv.z),
                rv.w + fmaf(sv.w, gate, mv.w));
            dr4[e4] = outv;
            ss = fmaf(outv.x, outv.x, fmaf(outv.y, outv.y, fmaf(outv.z, outv.z, fmaf(outv.w, outv.w, ss))));
        }
        ss = warp_reduce_sum<64, true>(ss);
        __syncthreads();
        if (lane == 0) {
            s_w[warp] = ss;
        }
        __syncthreads();
        const float sum_sq = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
        const float scale  = rsqrtf(sum_sq / (float) E + eps);
        for (int e4 = tid; e4 < E4; e4 += 512) {
            const float4 outv = dr4[e4];
            const float4 nw   = nw4[e4];
            dn4[e4] = make_float4(scale * outv.x * nw.x, scale * outv.y * nw.y, scale * outv.z * nw.z, scale * outv.w * nw.w);
        }
    }
#else
    GGML_UNUSED_VARS(experts, expert_scale, weights, w, x, shexp_out, residual, norm_w, dst_res, dst_norm, E, n_expert_used, eps, aq, ad);
    NO_DEVICE_CODE;
#endif
}

struct ggml_cuda_shexp_gate_match {
    ggml_tensor * w         = nullptr;
    ggml_tensor * x         = nullptr;
    ggml_tensor * shexp_out = nullptr;
    ggml_tensor * moe_out   = nullptr;
    ggml_tensor * dst       = nullptr;
};

struct ggml_cuda_shexp_norm_match {
    ggml_tensor * w         = nullptr;
    ggml_tensor * x         = nullptr;
    ggml_tensor * shexp_out = nullptr;
    ggml_tensor * moe_out   = nullptr;
    ggml_tensor * residual  = nullptr;
    ggml_tensor * norm_w    = nullptr;
    ggml_tensor * dst_res   = nullptr;
    ggml_tensor * dst_norm  = nullptr;
    float         eps       = 0.0f;
};

static bool ggml_cuda_match_shexp_norm_fuse(
        const ggml_cgraph * cgraph, int i, int cc, ggml_cuda_shexp_norm_match & m) {
    if (!ggml_cuda_shexp_gate_fuse_enabled() || !ggml_cuda_shexp_norm_fuse_enabled() ||
        !GGML_CUDA_CC_IS_CDNA2(cc) || i + 6 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * mm   = cgraph->nodes[i];
    ggml_tensor * sig  = cgraph->nodes[i + 1];
    ggml_tensor * mul  = cgraph->nodes[i + 2];
    ggml_tensor * add3 = cgraph->nodes[i + 3];
    ggml_tensor * add4 = cgraph->nodes[i + 4];
    ggml_tensor * rms5 = cgraph->nodes[i + 5];
    ggml_tensor * mul6 = cgraph->nodes[i + 6];
    if (mm->op != GGML_OP_MUL_MAT || sig->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        mul->op != GGML_OP_MUL || add3->op != GGML_OP_ADD ||
        add4->op != GGML_OP_ADD || rms5->op != GGML_OP_RMS_NORM || mul6->op != GGML_OP_MUL) {
        return false;
    }
    if (sig->src[0] != mm || rms5->src[0] != add4) {
        return false;
    }
    ggml_tensor * w = mm->src[0];
    ggml_tensor * x = mm->src[1];
    if (!w || !x || w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || add3->type != GGML_TYPE_F32 ||
        add4->type != GGML_TYPE_F32 || rms5->type != GGML_TYPE_F32 || mul6->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    const int64_t E = w->ne[0];
    const int64_t T = x->ne[1];
    if (E <= 0 || (E & 3) != 0 || T <= 0 || x->ne[0] != E) {
        return false;
    }
    ggml_tensor * shexp_out = mul->src[1] == sig && mul->src[0] != sig ? mul->src[0]
                            : (mul->src[0] == sig && mul->src[1] != sig ? mul->src[1] : nullptr);
    ggml_tensor * moe_out   = add3->src[1] == mul && add3->src[0] != mul ? add3->src[0]
                            : (add3->src[0] == mul && add3->src[1] != mul ? add3->src[1] : nullptr);
    ggml_tensor * residual  = add4->src[1] == add3 && add4->src[0] != add3 ? add4->src[0]
                            : (add4->src[0] == add3 && add4->src[1] != add3 ? add4->src[1] : nullptr);
    ggml_tensor * norm_w    = mul6->src[0] == rms5 && mul6->src[1] != rms5 ? mul6->src[1]
                            : (mul6->src[1] == rms5 && mul6->src[0] != rms5 ? mul6->src[0] : nullptr);
    if (!shexp_out || !moe_out || !residual || !norm_w ||
        shexp_out->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32 ||
        residual->type != GGML_TYPE_F32 || norm_w->type != GGML_TYPE_F32) {
        return false;
    }
    if (shexp_out->ne[0] != E || shexp_out->ne[1] != T || shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1 ||
        moe_out->ne[0]   != E || moe_out->ne[1]   != T || moe_out->ne[2]   != 1 || moe_out->ne[3]   != 1 ||
        residual->ne[0]  != E || residual->ne[1]  != T || residual->ne[2]  != 1 || residual->ne[3]  != 1 ||
        add4->ne[0]      != E || add4->ne[1]      != T || add4->ne[2]      != 1 || add4->ne[3]      != 1 ||
        mul6->ne[0]      != E || mul6->ne[1]      != T || mul6->ne[2]      != 1 || mul6->ne[3]      != 1 ||
        norm_w->ne[0]    != E || ggml_nrows(norm_w) != 1) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(shexp_out) ||
        !ggml_is_contiguous(moe_out) || !ggml_is_contiguous(residual) || !ggml_is_contiguous(norm_w) ||
        !ggml_is_contiguous(add4) || !ggml_is_contiguous(mul6)) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms5->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL },
            { i + 4, i + 6 })) {
        return false;
    }
    m.w         = w;
    m.x         = x;
    m.shexp_out = shexp_out;
    m.moe_out   = moe_out;
    m.residual  = residual;
    m.norm_w    = norm_w;
    m.dst_res   = add4;
    m.dst_norm  = mul6;
    m.eps       = eps;
    return true;
}

static bool ggml_cuda_match_shexp_gate_fuse(
        const ggml_cgraph * cgraph, int i, int cc, ggml_cuda_shexp_gate_match & m) {
    if (!ggml_cuda_shexp_gate_fuse_enabled() || !GGML_CUDA_CC_IS_CDNA2(cc) || i + 3 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * mm  = cgraph->nodes[i];
    ggml_tensor * sig = cgraph->nodes[i + 1];
    ggml_tensor * mul = cgraph->nodes[i + 2];
    ggml_tensor * add = cgraph->nodes[i + 3];
    if (mm->op != GGML_OP_MUL_MAT || sig->op != GGML_OP_UNARY ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD) {
        return false;
    }
    if (sig->src[0] != mm) {
        return false;
    }
    ggml_tensor * w = mm->src[0];
    ggml_tensor * x = mm->src[1];
    if (!w || !x || w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    const int64_t E = w->ne[0];
    const int64_t T = x->ne[1];
    if (E <= 0 || (E & 3) != 0 || T <= 0 || x->ne[0] != E) {
        return false;
    }
    ggml_tensor * shexp_out = nullptr;
    if (mul->src[1] == sig && mul->src[0] != sig) {
        shexp_out = mul->src[0];
    } else if (mul->src[0] == sig && mul->src[1] != sig) {
        shexp_out = mul->src[1];
    } else {
        return false;
    }
    ggml_tensor * moe_out = nullptr;
    if (add->src[1] == mul && add->src[0] != mul) {
        moe_out = add->src[0];
    } else if (add->src[0] == mul && add->src[1] != mul) {
        moe_out = add->src[1];
    } else {
        return false;
    }
    if (!shexp_out || !moe_out || shexp_out->type != GGML_TYPE_F32 || moe_out->type != GGML_TYPE_F32) {
        return false;
    }
    if (shexp_out->ne[0] != E || shexp_out->ne[1] != T || shexp_out->ne[2] != 1 || shexp_out->ne[3] != 1 ||
        moe_out->ne[0]   != E || moe_out->ne[1]   != T || moe_out->ne[2]   != 1 || moe_out->ne[3]   != 1 ||
        add->ne[0]       != E || add->ne[1]       != T || add->ne[2]       != 1 || add->ne[3]       != 1) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(shexp_out) || !ggml_is_contiguous(moe_out) || !ggml_is_contiguous(add)) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 })) {
        return false;
    }
    m.w         = w;
    m.x         = x;
    m.shexp_out = shexp_out;
    m.moe_out   = moe_out;
    m.dst       = add;
    return true;
}
#endif

static bool ggml_cuda_moe_weighted_reduction_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_MOE_WEIGHTED_REDUCTION");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

// #25952: fuse MoE expert weighting + ordered ADD reduction (k = 2..15).
// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most 31 nodes, so k <= 15.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    if (!ggml_cuda_moe_weighted_reduction_enabled()) {
        return false;
    }
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    static const int min_tokens = [] {
        const char * e = getenv("GGML_CUDA_MOE_WEIGHTED_REDUCTION_MIN_TOKENS");
        return e != nullptr ? atoi(e) : 1;
    }();
    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS || n_tokens < min_tokens) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

static const char k_c27r6_wave8_hip_defaults_marker[] __attribute__((used)) =
    GGML_C27R6_WAVE8_CHAMPION_DEFAULTS_MARKER;

static bool ggml_cuda_topk_moe_stage_enabled() {
    static const bool enabled = [] {
        return ggml_c27r6_default_hip_topk_moe_stage(getenv("GGML_HIP_TOPK_MOE_STAGE"));
    }();
    return enabled;
}

static bool ggml_cuda_topk_moe_only_logits_overlap(const ggml_cgraph * cgraph, const int node_idx, const int node_count,
                                                   const int * out_nodes, const int out_count,
                                                   const ggml_tensor * logits) {
    auto range = [](const ggml_tensor * t, int64_t & s, int64_t & e) {
        s = (int64_t) t->data;
        e = s + ggml_backend_buft_get_alloc_size(t->buffer->buft, t);
    };
    for (int i = 0; i < out_count; ++i) {
        int64_t ds, de;
        range(cgraph->nodes[out_nodes[i]], ds, de);
        for (int j = node_idx; j < node_idx + node_count; ++j) {
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];
                if (!src || src->op == GGML_OP_NONE || src == logits) {
                    continue;
                }
                bool elided = false;
                for (int k = node_idx; k < j; ++k) {
                    if (cgraph->nodes[k] == src) {
                        elided = true;
                        break;
                    }
                }
                if (elided) {
                    continue;
                }
                int64_t ss, se;
                range(src, ss, se);
                if ((ss <= ds && ds < se) || (ds <= ss && ss < de)) {
                    return false;
                }
            }
        }
    }
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    if (ggml_cuda_q8ip_any()) {   // DTREE-0-Q8MF-REPACK-INPLACE: never fuse over an in-place packed weight
        for (int j = node_idx; j < node_idx + (int) ops.size() && j < cgraph->n_nodes; ++j) {
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                const ggml_tensor * sk = cgraph->nodes[j]->src[k];
                if (sk && ggml_cuda_q8ip_is_packed(sk->view_src ? sk->view_src : sk)) {
                    return false;
                }
            }
        }
    }

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            return true;
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip

#if defined(GGML_USE_HIP)
// O(N) chain check: `nuse`/`first_use` are precomputed per-graph reference counts / min user index.
static bool ggml_cuda_shexp9_chain(const ggml_cgraph * g, int i, ggml_op op,
        const std::unordered_map<const ggml_tensor *, int> & nuse) {
    if (i + 3 >= g->n_nodes) { return false; }
    auto u = g->nodes[i];
    auto a = g->nodes[i + 1];
    auto h = g->nodes[i + 2];
    auto d = g->nodes[i + 3];
    // Wave 35C: T > 1 only as allowed by GGML_HIP_MOE_SHEXP_T (default 3: T = 5..32). Routed src1 is [2048, 1, T], shared src1 is [2048, T].
    const bool    id = op == GGML_OP_MUL_MAT_ID;
    const int64_t T  = u->op == op && u->src[1] ? u->src[1]->ne[id ? 2 : 1] : 0;
    // Wave 40 (GGML_HIP_Q4_MOE_W40=3): routed Q4_K + shared Q8_0, T = 1..32. A shared chain is only moved if a routed one matches.
    const bool q8_ok = ggml_cuda_q8_moe_shexp9_enabled() && (T == 1 || ggml_cuda_q8_moe_shexp_t_supported(T));
    const bool q4_ok = ggml_cuda_q4_moe_w40_shexp_allows_t(T);
    const bool q4    = id && q4_ok && u->src[0] && u->src[0]->type == GGML_TYPE_Q4_K;
    if (!(q4 || q8_ok || (!id && q4_ok))) { return false; }
    const ggml_type wtype = q4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q8_0;
    if (u->op != op || a->op != op || h->op != GGML_OP_GLU || d->op != op ||
            ggml_get_glu_op(h) != GGML_GLU_OP_SWIGLU || !((h->src[0] == a && h->src[1] == u) || (h->src[0] == u && h->src[1] == a)) ||
            d->src[1] != h || u->src[1] != a->src[1] ||
            !u->src[0] || !a->src[0] || !d->src[0] ||
            u->src[0]->op != GGML_OP_NONE || a->src[0]->op != GGML_OP_NONE ||
            d->src[0]->op != GGML_OP_NONE ||
            u->src[0]->type != wtype || a->src[0]->type != wtype ||
            d->src[0]->type != wtype || (q4 && ggml_get_op_params_i32(h, 1) != 0) || u->ne[0] != 512 || d->ne[0] != 2048 ||
            u->src[1]->ne[0] != 2048 || u->src[1]->ne[id ? 1 : 2] != 1 || u->ne[2] != (id ? T : 1) ||
            !ggml_is_contiguous(u->src[0]) || !ggml_is_contiguous(a->src[0]) ||
            !ggml_is_contiguous(d->src[0])) { return false; }
    if (op == GGML_OP_MUL_MAT_ID) {
        if (u->ne[1] != 8 || u->src[1]->ne[1] != 1 || !u->src[2] ||
                u->src[2] != a->src[2] || u->src[2] != d->src[2]) { return false; }
        if (T > 1 && (u->src[0]->ne[2] != 256 || u->src[1]->ne[3] != 1 || u->src[2]->ne[0] != 8 ||
                u->src[2]->ne[1] != T || d->ne[1] != 8 || d->ne[2] != T)) { return false; }
    } else if (ggml_nelements(u) != 512 * T || ggml_nelements(d) != 2048 * T) { return false; }
    // u, a, h may only be referenced by h (i+2) and d (i+3).
    for (int k = 0; k < 3; ++k) {
        auto t = g->nodes[i + k];
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) { return false; }
        int local = 0;
        for (auto src : h->src) { local += src == t; }
        for (auto src : d->src) { local += src == t; }
        auto it = nuse.find(t);
        if ((it == nuse.end() ? 0 : it->second) != local) { return false; }
    }
    return true;
}

// Wave 35C: the shared chain h..h+3 may move next to the routed chain r..r+3 only if its inputs are computed before r
// and no node it crosses writes in place to one of them.
static bool ggml_cuda_shexp_t_can_move(const ggml_cgraph * g, int h, int r) {
    auto root = [](const ggml_tensor * t) {
        while (t->view_src) { t = t->view_src; }
        return t;
    };
    const ggml_tensor * in[4] = { g->nodes[h]->src[0], g->nodes[h+1]->src[0], g->nodes[h+3]->src[0], g->nodes[h]->src[1] };
    for (int j = std::min(h, r); j < std::max(h, r); ++j) {
        const ggml_tensor * t = g->nodes[j];
        const bool writes = t->view_src && !ggml_cuda_is_view_or_noop(t);
        for (const ggml_tensor * s : in) {
            if ((j >= r && t == s) || (writes && root(t) == root(s))) { return false; }
        }
    }
    return true;
}

static void ggml_cuda_shexp9_order(ggml_cgraph * g, ggml_backend_graph_optimize_params * params) {
    if ((getenv("GGML_CUDA_DISABLE_FUSION") && atoi(getenv("GGML_CUDA_DISABLE_FUSION"))) ||
            (!ggml_cuda_q8_moe_shexp9_enabled() && ggml_cuda_q4_moe_w40_mode() != 3) || !params || !params->add_alloc_dep) { return; }
    auto base = [](ggml_tensor * t) {
        while (t->view_src && t->view_offs == 0) { t = t->view_src; }
        return t;
    };
    const int n = g->n_nodes;
    // Pass 1: reference counts + first user index.
    std::unordered_map<const ggml_tensor *, int> nuse, first_use;
    nuse.reserve(2 * n); first_use.reserve(2 * n);
    for (int j = 0; j < n; ++j) {
        for (auto src : g->nodes[j]->src) {
            if (!src) { continue; }
            ++nuse[src];
            first_use.emplace(src, j);
        }
    }
    // Pass 2: collect chains; shared chain keyed by base(src[1]) (first one wins, as before).
    std::unordered_map<const ggml_tensor *, int> shared_by_base;
    std::vector<int> routed;
    for (int j = 0; j + 3 < n; ++j) {
        if (ggml_cuda_shexp9_chain(g, j, GGML_OP_MUL_MAT_ID, nuse)) { routed.push_back(j); j += 3; continue; }
        if (ggml_cuda_shexp9_chain(g, j, GGML_OP_MUL_MAT, nuse)) {
            shared_by_base.emplace(base(g->nodes[j]->src[1]), j); j += 3;
        }
    }
    if (routed.empty() || shared_by_base.empty()) { return; }
    // Per-node action: 0 keep, 1 skip, 2 = routed first (emit prefix), 3 = rd (emit shared[3] after).
    std::unordered_map<const ggml_tensor *, std::pair<int, int>> act; // tensor -> (kind, pair idx)
    struct pair_t { ggml_tensor * s[4]; ggml_tensor * ru, * ra, * rg; };
    std::vector<pair_t> pairs;
    for (int r : routed) {
        auto it = shared_by_base.find(base(g->nodes[r]->src[1]));
        if (it == shared_by_base.end() || it->second < 0) { continue; }
        const int h = it->second;
        const int64_t T = g->nodes[r]->src[1]->ne[2];
        if (g->nodes[h]->src[1]->ne[1] != T || ((T > 1 || g->nodes[r]->src[0]->type == GGML_TYPE_Q4_K) && !ggml_cuda_shexp_t_can_move(g, h, r))) { continue; }
        pair_t p = {{g->nodes[h+2]->src[1], g->nodes[h+2]->src[0], g->nodes[h+2], g->nodes[h+3]},
            g->nodes[r+2]->src[1], g->nodes[r+2]->src[0], g->nodes[r+2]};
        auto fu = first_use.find(p.s[3]);
        if (fu != first_use.end() && fu->second <= r + 3) { continue; }
        it->second = -1;
        const int pi = (int) pairs.size();
        pairs.push_back(p);
        for (int k = 0; k < 4; ++k) { act[p.s[k]] = {1, pi}; }
        act[g->nodes[r]] = {2, pi};
        act[g->nodes[r] == p.ru ? p.ra : p.ru] = {1, pi};
        act[g->nodes[r+3]] = {3, pi};
    }
    if (pairs.empty()) { return; }
    // Pass 3: single emission pass.
    std::vector<ggml_tensor *> order;
    order.reserve(n);
    for (int j = 0; j < n; ++j) {
        auto t = g->nodes[j];
        auto it = act.find(t);
        if (it == act.end()) { order.push_back(t); continue; }
        const pair_t & p = pairs[it->second.second];
        switch (it->second.first) {
            case 1: break;
            case 2: order.insert(order.end(), p.s, p.s + 3); order.push_back(p.ru); order.push_back(p.ra); break;
            case 3: order.push_back(t); order.push_back(p.s[3]); break;
        }
    }
    GGML_ASSERT((int) order.size() == n);
    std::copy(order.begin(), order.end(), g->nodes);
    for (const pair_t & p : pairs) {
        params->add_alloc_dep(params->user_data, p.s[0]->src[1], p.rg);
        params->add_alloc_dep(params->user_data, p.s[0]->src[0], p.rg);
        params->add_alloc_dep(params->user_data, p.s[1]->src[0], p.rg);
        params->add_alloc_dep(params->user_data, p.ru->src[1], p.rg);
        params->add_alloc_dep(params->user_data, p.s[2], p.s[3]);
        params->add_alloc_dep(params->user_data, p.rg, p.s[3]);
        if (p.ru->src[1]->ne[2] > 1 || p.ru->src[0]->type == GGML_TYPE_Q4_K) {
            // the fused down reads ids while writing s[3]
            params->add_alloc_dep(params->user_data, p.ru->src[2], p.s[3]);
        }
    }
}
#endif

// WAVE 28B-2: elide the dense O(n_kv) QSA mask build (FILL(-inf), FILL(0), SET_ROWS, ADD(base_mask)) feeding a
// FLASH_ATTN_EXT that ggml_cuda_qsa_sparse_try() handles: the fused kernel reads only src[5]=top_k and
// src[6]=base_mask, never the dense mask. Nodes are elided only when every consumer of the chain is the chain
// itself or the FA. If the fused path declines at run time, the elided nodes are materialized lazily, in graph
// order, right before the dense FA, so the result is bit-identical either way. GGML_HIP_QSA_ELIDE_MASK=0 disables.
struct ggml_cuda_qsa_elide_plan {
    std::unordered_set<const ggml_tensor *> skip;
    std::unordered_map<const ggml_tensor *, int> sigmoid_tails;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> score_keys;
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> anchors;   // FA -> elided nodes, graph order
};

static bool ggml_cuda_qsa_elide_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_HIP_QSA_ELIDE_MASK");
        const char * s = getenv("GGML_CUDA_QSA_SPARSE");
        return (e == nullptr || atoi(e) != 0) && (s == nullptr || atoi(s) != 0);
    }();
    return v;
}

static void ggml_cuda_qsa_elide_build_plan(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, ggml_cuda_qsa_elide_plan & plan,
                                           const std::unordered_set<const ggml_tensor *> * claimed) {
    if (!ggml_cuda_qsa_elide_enabled()) {
        return;
    }
    std::unordered_map<const ggml_tensor *, int> idx;
    idx.reserve(cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        idx[cgraph->nodes[i]] = i;
    }

    for (int fi = 0; fi < cgraph->n_nodes; ++fi) {
        ggml_tensor * fa = cgraph->nodes[fi];
        if (fa->op != GGML_OP_FLASH_ATTN_EXT || fa->src[5] == nullptr || fa->src[6] == nullptr || fa->src[3] == nullptr) {
            continue;
        }
        ggml_qsa_h12_match m;
        if (!ggml_qsa_h12_match_mask(fa, m, nullptr) || m.fused_topk_mask) {
            continue;   // only the classic ADD(SET_ROWS(FILL(-inf), FILL(0), top_k), base) chain
        }

        // collect the chain: every node reached from fa->src[3] through views/cpy, the ADD, the SET_ROWS side
        // (with its views), and both FILLs (with their views). base_mask and top_k are NOT part of the chain.
        std::unordered_set<const ggml_tensor *> chain;
        bool ok = true;
        const auto add_walk = [&](ggml_tensor * t, bool allow_cpy) -> ggml_tensor * {
            while (t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                         (allow_cpy && (t->op == GGML_OP_CPY || t->op == GGML_OP_CONT)))) {
                chain.insert(t);
                t = t->src[0];
            }
            return t;
        };
        ggml_tensor * add = add_walk(fa->src[3], true);
        if (!add || add->op != GGML_OP_ADD) continue;
        chain.insert(add);
        ggml_tensor * sr = nullptr;
        for (int side = 0; side < 2 && !sr; ++side) {
            ggml_tensor * s = add->src[side];
            std::unordered_set<const ggml_tensor *> save = chain;
            ggml_tensor * r = add_walk(s, false);
            if (r && r->op == GGML_OP_SET_ROWS && add->src[1 - side] == m.mask) {
                sr = r;
            } else {
                chain.swap(save);
            }
        }
        if (!sr) continue;
        chain.insert(sr);
        // ggml_set_rows stores src[0]=values (FILL(0)), src[1]=idx (top_k), src[2]=dst (FILL(-inf)); result views dst
        ggml_tensor * fill_inf = add_walk(sr->src[2], false);
        ggml_tensor * fill_0   = add_walk(sr->src[0], false);
        if (!ggml_qsa_h12_is_fill(fill_inf, -INFINITY) || !ggml_qsa_h12_is_fill(fill_0, 0.0f)) {
            continue;
        }
        chain.insert(fill_inf);
        chain.insert(fill_0);

        // every chain node must be a graph node before the FA (views may be absent from nodes), not an output,
        // not claimed by another planner, and not already elided
        std::vector<ggml_tensor *> ordered;
        for (const ggml_tensor * c : chain) {
            if (c->flags & GGML_TENSOR_FLAG_OUTPUT) { ok = false; break; }
            if (claimed && claimed->count(c)) { ok = false; break; }
            if (plan.skip.count(c)) { ok = false; break; }
            const auto it = idx.find(c);
            if (it == idx.end()) {
                if (!ggml_cuda_is_view_or_noop(c)) { ok = false; break; }
                continue;
            }
            if (it->second >= fi) { ok = false; break; }
        }
        if (!ok) continue;

        // no consumer outside {chain, fa}: the dense mask must be dead apart from the FA's src[3]
        for (int j = 0; j < cgraph->n_nodes && ok; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (n == fa || chain.count(n)) continue;
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = n->src[s];
                if (src && chain.count(src)) { ok = false; break; }
                if (n->view_src && chain.count(n->view_src)) { ok = false; break; }
            }
        }
        for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
            if (s != 3 && fa->src[s] && chain.count(fa->src[s])) ok = false;
        }
        if (!ok) continue;

        for (int j = 0; j < fi; ++j) {
            ggml_tensor * n = cgraph->nodes[j];
            if (chain.count(n)) {
                ordered.push_back(n);
                plan.skip.insert(n);
            }
        }
        plan.anchors.emplace(fa, std::move(ordered));
    }

    const char * disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION");
    if (disable_fusion && atoi(disable_fusion)) return;

#if defined(GGML_USE_HIP)
    if (ggml_qsa_sigmoid_w32f_enabled()) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * fa = cgraph->nodes[i];
            if (!plan.anchors.count(fa)) continue;
            const int n = ggml_qsa_sigmoid_match(cgraph, i);
            bool available = n != 0;
            for (int j = i; j < i + n && available; ++j) {
                const ggml_tensor * t = cgraph->nodes[j];
                available = !(claimed && claimed->count(t)) && !plan.skip.count(t);
            }
            if (available) plan.sigmoid_tails.emplace(fa, n);
        }
    }
#endif

    // Score cached keys in place: the fused scorer already accepts the store's stream stride.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * mm = cgraph->nodes[i];
        if (mm->op != GGML_OP_MUL_MAT || (claimed && claimed->count(mm))) continue;
        const ggml_tensor * copy = mm->src[0];
        if (!copy || copy->op != GGML_OP_CONT || (copy->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (claimed && claimed->count(copy)) || plan.skip.count(copy)) continue;
        const auto ci = idx.find(copy);
        if (ci == idx.end() || ci->second >= i || ggml_node_get_use_count(cgraph, ci->second) != 1) continue;
        const ggml_tensor * key = copy->src[0];
        const ggml_tensor * root = key ? key->view_src : nullptr;
        if (!key || key->op != GGML_OP_VIEW || key->ne[2] <= 1 ||
            key->type != copy->type || !ggml_are_same_shape(key, copy) ||
            !root || root->op != GGML_OP_NONE || !root->buffer || !root->data ||
            ggml_backend_buffer_get_type(root->buffer) != ggml_backend_cuda_buffer_type(ctx.device)) continue;
        if (!ggml_cuda_try_qsa_score_fuse(ctx, cgraph, i, nullptr, true)) continue;
        const int skip = ggml_cuda_try_qsa_score_fuse(ctx, cgraph, i, key, true);
        if (!skip) continue;
        bool unclaimed = true;
        for (int j = i; j <= i + skip; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if ((claimed && claimed->count(n)) || plan.skip.count(n)) { unclaimed = false; break; }
        }
        if (!unclaimed) continue;
        const uintptr_t lo = (uintptr_t) key->data, hi = lo + ggml_nbytes(key);
        bool stable = true;
        for (int j = ci->second + 1; j < i; ++j) {
            const ggml_tensor * w = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(w) || (w->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) continue;
            const uintptr_t wl = (uintptr_t) w->data, wh = wl + ggml_nbytes(w);
            if (lo < wh && wl < hi) { stable = false; break; }
        }
        if (stable) {
            plan.skip.insert(copy);
            plan.score_keys.emplace(mm, key);
        }
    }
}

#if defined(GGML_USE_HIP)
// Node order made by ggml_cuda_shexp9_order: shared { up, gate, glu }, routed { up, gate, glu }, routed down, shared down.
static bool ggml_cuda_shexp9_match_up(const ggml_cgraph * cgraph, const int i) {
    const int outputs[2] = {i + 2, i + 5};
    const ggml_op ops[6] = {GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU,
        GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU};
    return i + 5 < cgraph->n_nodes &&
        ggml_can_fuse_subgraph(cgraph, i, 6, ops, outputs, 2) &&
        cgraph->nodes[i+2]->src[0] == cgraph->nodes[i+1] &&
        cgraph->nodes[i+2]->src[1] == cgraph->nodes[i] &&
        cgraph->nodes[i+5]->src[0] == cgraph->nodes[i+4] &&
        cgraph->nodes[i+5]->src[1] == cgraph->nodes[i+3] &&
        cgraph->nodes[i]->src[1] == cgraph->nodes[i+1]->src[1] &&
        cgraph->nodes[i+3]->src[1] == cgraph->nodes[i+4]->src[1] &&
        cgraph->nodes[i+3]->src[2] == cgraph->nodes[i+4]->src[2] &&
        ggml_get_glu_op(cgraph->nodes[i+2]) == GGML_GLU_OP_SWIGLU &&
        ggml_get_glu_op(cgraph->nodes[i+5]) == GGML_GLU_OP_SWIGLU &&
        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2);
}

static bool ggml_cuda_shexp9_match_down(const ggml_cgraph * cgraph, const int i) {
    const int outputs[2] = {i, i + 1};
    const ggml_op ops[2] = {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT};
    return i >= 6 && i + 1 < cgraph->n_nodes &&
        cgraph->nodes[i]->src[1] == cgraph->nodes[i-1] &&
        cgraph->nodes[i+1]->src[1] == cgraph->nodes[i-4] &&
        ggml_can_fuse_subgraph(cgraph, i, 2, ops, outputs, 2) &&
        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, outputs, 2);
}
#endif

// GGML_HIP_MMID_CLAMP_FUSE (default 1): MUL_MAT_ID gate+up, CLAMP(gate, -inf, limit), CLAMP(up, -limit, limit),
// SWIGLU (DeepSeek V4/V4.1 MoE) as one fused MMVQ. Single token only: ggml_cuda_should_fuse_mul_mat_vec_q accepts
// more tokens only for kernels that all reject clamp_limit.
static bool ggml_cuda_try_mmid_clamp_swiglu(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_MMID_CLAMP_FUSE");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled || cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID || i + 5 > cgraph->n_nodes) {
        return false;
    }

    static const ggml_op ops[2][5] = {
        { GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP,      GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP, GGML_OP_GLU },
        { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP,      GGML_OP_CLAMP, GGML_OP_GLU },
    };
    const int out_nodes[] = { i + 4 };
    if ((!ggml_can_fuse_subgraph(cgraph, i, 5, ops[0], out_nodes, 1) &&
         !ggml_can_fuse_subgraph(cgraph, i, 5, ops[1], out_nodes, 1)) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, out_nodes, 1)) {
        return false;
    }

    // every elided node is used inside these five nodes only, so the sources below are the matched nodes
    ggml_tensor * glu    = cgraph->nodes[i + 4];
    ggml_tensor * gate_c = glu->src[0];
    ggml_tensor * up_c   = glu->src[1];
    if (!gate_c || !up_c || gate_c == up_c || gate_c->op != GGML_OP_CLAMP || up_c->op != GGML_OP_CLAMP ||
            ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    ggml_tensor * gate = gate_c->src[0];
    ggml_tensor * up   = up_c->src[0];
    auto matched = [&](const ggml_tensor * t) {
        return std::find(cgraph->nodes + i, cgraph->nodes + i + 4, t) != cgraph->nodes + i + 4;
    };
    if (gate == up || !matched(gate) || !matched(up) || !matched(gate_c) || !matched(up_c) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, glu, nullptr, nullptr, nullptr, nullptr, up_c, gate_c)) {
        return false;
    }

    const float limit = ggml_get_op_params_f32(gate_c, 1);
    if (!(limit > 0.0f) || limit == INFINITY || ggml_get_op_params_f32(gate_c, 0) != -INFINITY ||
            ggml_get_op_params_f32(up_c, 0) != -limit || ggml_get_op_params_f32(up_c, 1) != limit) {
        return false;
    }

    ggml_cuda_mm_fusion_args_host fusion_data{};
    fusion_data.gate        = gate->src[0];
    fusion_data.glu_op      = GGML_GLU_OP_SWIGLU;
    fusion_data.clamp_limit = limit;
    if (up->ne[2] != 1 || !ggml_is_quantized(up->src[0]->type) || !ggml_cuda_should_fuse_mul_mat_vec_q(up, &fusion_data)) {
        return false;
    }
    ggml_cuda_mul_mat_vec_q(ctx, up->src[0], up->src[1], up->src[2], glu, &fusion_data);
    return true;
}

// GGML_HIP_HC_POST_3OP (default 1): SIGMOID -> SCALE -> DSV4_HC_POST. Other nodes (DSV4_HC_COMB, a whole FFN) may sit
// between SCALE and DSV4_HC_POST, so the sigmoid and scale are recorded in ctx.hc_post_gates, which
// ggml_cuda_op_dsv4_hc_post reads. Without a usable DSV4_HC_POST in this graph (another split, or the gate memory gets
// reused in between), SIGMOID + SCALE run as one kernel if the pair belongs to a DSV4 hyper-connection shape.
// Call with i at SIGMOID. Returns true if SIGMOID and SCALE are done.
static bool ggml_cuda_try_hc_post_3op(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const int n_nodes_full) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_HIP_HC_POST_3OP");
        return e == nullptr || atoi(e) != 0;
    }();
    const ggml_tensor * sig = cgraph->nodes[i];
    if (!enabled || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
            !ctx.stream_context().concurrent_events.empty() ||
            !ggml_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE })) {
        return false;
    }
    ggml_tensor *       scale = cgraph->nodes[i + 1];
    const ggml_tensor * x     = sig->src[0];
    if (x->ne[0] != 4 || ggml_nrows(x) != x->ne[1] || !ggml_are_same_shape(x, scale) ||
            x->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(sig) || !ggml_is_contiguous(scale)) {
        return false;
    }
    const float s = ggml_get_op_params_f32(scale, 0);
    const float b = ggml_get_op_params_f32(scale, 1);

    // In place, the live SCALE node keeps the gate input allocated until DSV4_HC_POST. A leaf has its own memory.
    if ((x->data == scale->data || x->op == GGML_OP_NONE) && ggml_node_has_n_uses(cgraph, i + 1, 1)) {
        for (int j = i + 2; j < n_nodes_full; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                if (n->src[0] == scale || n->view_src == scale) {
                    break;
                }
                continue;
            }
            // the gate input has to survive until DSV4_HC_POST has read it, so its output must not overlap either
            if (ggml_cuda_tensors_overlap(n, x)) {
                break;
            }
            if (n->op == GGML_OP_DSV4_HC_POST && n->src[2] == scale) {
                if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    break;
                }
                ctx.hc_post_gates[scale] = { x, s, b };
                return true;
            }
        }
    }

    if (x->data != scale->data && ggml_cuda_tensors_overlap(x, scale)) {
        return false;
    }
    ggml_cuda_dsv4_hc_gate(ctx, x, scale, s, b);
    return true;
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, std::vector<bool> & nodes_fused) {



    static bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion) {
        return 0;
    }

    if (ggml_cuda_try_hc_post_3op(*cuda_ctx, cgraph, i, (int) nodes_fused.size())) {
        return 1;
    }

#if defined(GGML_USE_HIP)
    // Wave 40 and shexp9 must precede ggml_cuda_shexp_w39, which would claim the shared expert on its own.
    if (ggml_cuda_q4_moe_w40_mode() == 3) {
        if (ggml_cuda_shexp9_match_up(cgraph, i) &&
                ggml_cuda_q4_moe_w40_shexp_try(*cuda_ctx, cgraph->nodes[i+5], cgraph->nodes[i+2], true)) {
            return 5;
        }
        if (ggml_cuda_shexp9_match_down(cgraph, i) &&
                ggml_cuda_q4_moe_w40_shexp_try(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i+1], false)) {
            return 1;
        }
    }
    if (ggml_cuda_q8_moe_shexp9_enabled()) {
        if (ggml_cuda_shexp9_match_up(cgraph, i) &&
                (ggml_cuda_q8_moe_shexp9_try(*cuda_ctx, cgraph->nodes[i+5], cgraph->nodes[i+2], true) ||
                 ggml_cuda_q8_moe_shexp_t_try(*cuda_ctx, cgraph->nodes[i+5], cgraph->nodes[i+2], true))) {
            return 5;
        }
        if (ggml_cuda_shexp9_match_down(cgraph, i) &&
                (ggml_cuda_q8_moe_shexp9_try(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i+1], false) ||
                 ggml_cuda_q8_moe_shexp_t_try(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i+1], false))) {
            return 1;
        }
    }
    if (i + 3 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, i,
                { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 2, i + 3 })) {
        auto * glu = cgraph->nodes[i + 2];
        auto * gate = glu->src[0];
        auto * up = glu->src[1];
        auto * down = cgraph->nodes[i + 3];
        const int outputs[] = {i + 2, i + 3};
        if (((gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
             (up == cgraph->nodes[i] && gate == cgraph->nodes[i + 1])) &&
                ggml_cuda_shexp_w39_supported(up, gate, glu, down, ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                !ggml_cuda_tensors_overlap(glu, down) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, outputs, 2)) {
            ggml_cuda_shexp_w39(*cuda_ctx, up, gate, glu, down);
            return 3;
        }
    }
#endif
    ggml_tensor * node = cgraph->nodes[i];

    // #25952 + WAVE 23A: fuse MoE expert weighting + ordered reduction (+ optional 7-op shexp gate + residual + RMS_NORM + mul)
    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
#if defined(GGML_USE_HIP)
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            const int s  = i + match.node_count;
            const int total_nodes = match.node_count + 7;
            ggml_cuda_shexp_norm_match snm;
            if (ggml_cuda_moe_shexp_norm_fuse_enabled() && total_nodes <= 31 &&
                s + 6 < cgraph->n_nodes &&
                ggml_cuda_match_shexp_norm_fuse(cgraph, s, cc, snm) &&
                snm.moe_out == match.dst &&
                match.experts->ne[0] == snm.w->ne[0] &&
                match.experts->ne[2] * match.experts->ne[3] == snm.x->ne[1]) {
                std::vector<ggml_op> ops_all(total_nodes);
                for (int k = 0; k < total_nodes; ++k) {
                    ops_all[k] = cgraph->nodes[i + k]->op;
                }
                const int out_idxs[2] = { s + 4, s + 6 };
                if (ggml_can_fuse_subgraph(cgraph, i, total_nodes, ops_all.data(), out_idxs, 2) &&
                    (((uintptr_t) match.experts->data) & 15u) == 0 &&
                    (((uintptr_t) snm.w->data) & 15u) == 0 && (((uintptr_t) snm.x->data) & 15u) == 0 &&
                    (((uintptr_t) snm.shexp_out->data) & 15u) == 0 && (((uintptr_t) snm.residual->data) & 15u) == 0 &&
                    (((uintptr_t) snm.norm_w->data) & 15u) == 0 && (((uintptr_t) snm.dst_res->data) & 15u) == 0 &&
                    (((uintptr_t) snm.dst_norm->data) & 15u) == 0 &&
                    snm.dst_res->data != snm.dst_norm->data &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, total_nodes, out_idxs, 2)) {
                    int32_t * aq = nullptr;
                    float   * ad = nullptr;
                    if (snm.x->ne[1] == 1 && snm.w->ne[0] <= 2048 && (snm.w->ne[0] & 1023) == 0) {
                        ggml_cuda_q8_m1_preq_claim(*cuda_ctx, snm.dst_norm->data, (int) (snm.w->ne[0] / 32), &aq, &ad);
                    }
                    if (snm.x->ne[1] == 1 && snm.w->ne[0] == 2048 && match.experts->ne[1] == 8 &&
                            q36_norm_w13b_enabled() && GGML_CUDA_CC_IS_CDNA2(cc)) {
                        bool wide = true;
                        for (const ggml_tensor * out : { snm.dst_res, snm.dst_norm }) {
                            for (const ggml_tensor * in : std::initializer_list<const ggml_tensor *> { match.experts, match.weights, snm.w, snm.x,
                                                           snm.shexp_out, snm.residual, snm.norm_w }) {
                                wide &= q36_norm_w13b_disjoint(out->data, ggml_nbytes(out), in->data, ggml_nbytes(in));
                            }
                            if (match.expert_scale != nullptr) {
                                wide &= q36_norm_w13b_disjoint(out->data, ggml_nbytes(out),
                                    match.expert_scale->data, ggml_nbytes(match.expert_scale));
                            }
                        }
                        (q36_moe_norm_w18b_enabled() ? k_q36_moe_norm_w13b_512 : k_q36_moe_norm_w13b)<<<wide ? 8 : 1, q36_moe_norm_w18b_enabled() ? 512 : 256, 0, cuda_ctx->stream()>>>(
                            (const float *) match.experts->data,
                            match.expert_scale ? (const float *) match.expert_scale->data : nullptr,
                            (const float *) match.weights->data,
                            (const float *) snm.w->data, (const float *) snm.x->data,
                            (const float *) snm.shexp_out->data, (const float *) snm.residual->data,
                            (const float *) snm.norm_w->data,
                            (float *) snm.dst_res->data, (float *) snm.dst_norm->data, snm.eps, aq, ad);
                    } else {
                        k_moe_red_shexp_add_rms_norm_mul_f32<<<(unsigned) snm.x->ne[1], 512, 0, cuda_ctx->stream()>>>(
                            (const float *) match.experts->data,
                            match.expert_scale ? (const float *) match.expert_scale->data : nullptr,
                            (const float *) match.weights->data,
                            (const float *) snm.w->data, (const float *) snm.x->data,
                            (const float *) snm.shexp_out->data, (const float *) snm.residual->data,
                            (const float *) snm.norm_w->data,
                            (float *) snm.dst_res->data, (float *) snm.dst_norm->data,
                            (int) snm.w->ne[0], (int) match.experts->ne[1], snm.eps, aq, ad);
                    }
                    return total_nodes - 1;
                }
            }
#endif
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // AK-C22-SMALLOP-FUSE F1: a run of same-layout CPY nodes in one launch (GGML_CUDA_AK_CPY_BATCH=1, default off)
    if (node->op == GGML_OP_CPY && ggml_cuda_ak_cpy_batch_enabled()) {
        const int n_skip = ggml_cuda_ak_cpy_batch_try(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    // DFLASH2-DRAFT-FLOOR-FUSE: dflash2 conv cont+repeat+add+pad+K taps in one launch (GGML_CUDA_AK_DF2_CONV_FUSE=1, default off)
    if (node->op == GGML_OP_CONT) {
        const int n_skip = ggml_cuda_ak_df2_conv_try(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    // DFLASH2 selector lattice: all build_post_sampling positions in one launch (GGML_CUDA_AK_DF2_SELECTOR_FUSE=1, default off)
    if (node->op == GGML_OP_FILL) {
        const int n_skip = ggml_cuda_ak_df2_sel_try(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    // AK-ASM-H15: concat + conv-state cpy + ssm_conv + silu + q/k l2_norm (default off since C19; GGML_CUDA_AK_H15=1 enables)
    // (at SSM_CONV it only skips a tail the fused kernel already computed at the CONCAT position)
    if (node->op == GGML_OP_CONCAT || node->op == GGML_OP_SSM_CONV) {
        const int n_skip = ggml_cuda_ak_h15_try(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    // AK-RF-27B-TAIL-FUSE G1: residual add + rms_norm + mul(weight) in one launch (GGML_CUDA_AK_ADD_RMS_NORM=1, default off).
    // C25-TAILFUSE3 (GGML_CUDA_AK_TF3_NORM_Q8MF=1): when planned in graph_optimize with a #31898 add_scratch act buffer,
    // also quantize mul_out into the stage-major q8mf act layout and cooperatively zero up to 2 non-overlapping I8PC/V5I dsts.
    if (node->op == GGML_OP_ADD && ggml_cuda_ak_add_rms_norm_enabled() && i + 2 < cgraph->n_nodes &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, { i, i + 2 }) &&
        ggml_cuda_ak_add_rms_norm_supported(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        ggml_tensor * rms_n = cgraph->nodes[i + 1];
        ggml_tensor * mul_n = cgraph->nodes[i + 2];
        bool ran_tf3 = false;
        if (ggml_cuda_ak_tf3_norm_q8mf_enabled() && !cuda_ctx->ak_tf3_producers.empty()) {
            auto it = cuda_ctx->ak_tf3_producers.find(node);
            if (it != cuda_ctx->ak_tf3_producers.end() && it->second.has_add &&
                it->second.mul_out == mul_n && it->second.prod_end == i + 2 &&
                it->second.act_scratch != nullptr && it->second.act_scratch->data != nullptr) {
                const auto & plan = it->second;
                const ggml_tensor * w = mul_n->src[0] == rms_n ? mul_n->src[1] : mul_n->src[0];
                const ggml_tensor * prod_tensors[6] = { node->src[0], node->src[1], node, w, mul_n, plan.act_scratch };
                float * z_ptr[2] = { nullptr, nullptr };
                int64_t z_s1[2]  = { 0, 0 };
                int     z_N[2]   = { 0, 0 };
                const ggml_tensor * z_ten[2] = { nullptr, nullptr };
                int n_zero = 0;
                for (size_t ci = 0; ci < plan.consumers.size() && n_zero < 2; ++ci) {
                    ggml_tensor * dst_c = plan.consumers[ci];
                    const int     idx_c = plan.consumer_idx[ci];
                    if (dst_c == nullptr || dst_c->data == nullptr || idx_c <= i + 2 || idx_c >= cgraph->n_nodes ||
                        cgraph->nodes[idx_c] != dst_c || !ggml_cuda_q8ip_mf_handles(dst_c->src[0], mul_n, dst_c)) {
                        continue;
                    }
                    bool safe = true;
                    for (const ggml_tensor * pt : prod_tensors) {
                        if (ggml_cuda_tensors_overlap(dst_c, pt)) { safe = false; break; }
                    }
                    for (int zk = 0; safe && zk < n_zero; ++zk) {
                        if (ggml_cuda_tensors_overlap(dst_c, z_ten[zk])) { safe = false; break; }
                    }
                    for (int m = i + 3; safe && m < idx_c; ++m) {
                        const ggml_tensor * mid = cgraph->nodes[m];
                        if (ggml_cuda_tensors_overlap(dst_c, mid)) { safe = false; break; }
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            if (mid->src[s] != nullptr && ggml_cuda_tensors_overlap(dst_c, mid->src[s])) {
                                safe = false;
                                break;
                            }
                        }
                    }
                    if (safe) {
                        z_ten[n_zero] = dst_c;
                        z_ptr[n_zero] = (float *) dst_c->data;
                        z_s1[n_zero]  = dst_c->nb[1] / sizeof(float);
                        z_N[n_zero]   = (int) dst_c->ne[0];
                        cuda_ctx->ak_tf3_dst_zeroed.insert(dst_c);
                        n_zero++;
                    }
                }
                ggml_cuda_op_ak_tf3_norm_q8mf_fused(*cuda_ctx, node, rms_n, mul_n, (char *) plan.act_scratch->data,
                    z_ptr[0], z_s1[0], z_N[0], z_ptr[1], z_s1[1], z_N[1]);
                cuda_ctx->ak_tf3_act_ready.insert(plan.act_scratch);
                ran_tf3 = true;
            }
        }
        if (!ran_tf3) {
            ggml_cuda_op_ak_add_rms_norm_fused(*cuda_ctx, node, rms_n, mul_n);
        }
        return 2;
    }

    // AK-RF-27B-TAIL-FUSE-2 G3: GDN gate ADD(alpha, dt) -> SOFTPLUS -> MUL(a) in one launch (GGML_CUDA_AK_TF2_G3=1, default off)
    if (node->op == GGML_OP_ADD && ggml_cuda_ak_tf2_enabled(3) && i + 2 < cgraph->n_nodes &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }, { i + 2 }) &&
        ggml_cuda_ak_tf2_g3_supported(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        ggml_cuda_ak_tf2_g3(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // AK-RF-27B-TAIL-FUSE-2 G5: GDN gated norm RMS_NORM -> MUL(w) -> SILU(z) -> MUL in one launch (GGML_CUDA_AK_TF2_G5=1)
    // (the model emits RESHAPE(z) between the two: no-op view nodes there are skipped, they run nothing on this backend)
    // G7 (GGML_CUDA_AK_TF2_G7=1, default off): the same chain with a SIGMOID gate (qwen4exp); supported() checks each knob
    if (node->op == GGML_OP_RMS_NORM && (ggml_cuda_ak_tf2_enabled(5) || ggml_cuda_ak_tf2_enabled(7)) &&
        i + 3 < cgraph->n_nodes) {
        int j = i + 2;
        while (j < cgraph->n_nodes && j < i + 6 && ggml_op_is_empty(cgraph->nodes[j]->op)) {
            ++j;
        }
        if (j + 1 < cgraph->n_nodes) {
            const int          idxs[4] = { i, i + 1, j, j + 1 };
            const enum ggml_op ops[4]  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
            const int          outs[1] = { j + 1 };
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 4, ops, outs, 1) &&
                ggml_cuda_ak_tf2_g5_supported(node, cgraph->nodes[i + 1], cgraph->nodes[j], cgraph->nodes[j + 1])) {
                ggml_cuda_ak_tf2_g5(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[j], cgraph->nodes[j + 1]);
                return j + 1 - i;
            }
        }
    }

    // WAVE 22B-2 (GGML_HIP_SHEXP_NORM_FUSE=1): 7-op shared-expert tail + residual + RMS_NORM + MUL mega-fusion
    // MUL_MAT(w_shexp[E,1], x[E,T]) -> SIGMOID -> MUL(shexp_out) -> ADD(moe_out) -> ADD(residual) -> RMS_NORM -> MUL(norm_w)
#if defined(GGML_USE_HIP)
    if (node->op == GGML_OP_MUL_MAT && i + 6 < cgraph->n_nodes) {
        ggml_cuda_shexp_norm_match snm;
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int out_idxs[2] = { i + 4, i + 6 };
        if (ggml_cuda_match_shexp_norm_fuse(cgraph, i, cc, snm) &&
            (((uintptr_t) snm.w->data) & 15u) == 0 && (((uintptr_t) snm.x->data) & 15u) == 0 &&
            (((uintptr_t) snm.shexp_out->data) & 15u) == 0 && (((uintptr_t) snm.moe_out->data) & 15u) == 0 &&
            (((uintptr_t) snm.residual->data) & 15u) == 0 && (((uintptr_t) snm.norm_w->data) & 15u) == 0 &&
            (((uintptr_t) snm.dst_res->data) & 15u) == 0 && (((uintptr_t) snm.dst_norm->data) & 15u) == 0 &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 7, out_idxs, 2)) {
            k_shexp_gate_add_rms_norm_mul_f32<<<(unsigned) snm.x->ne[1], 512, 0, cuda_ctx->stream()>>>(
                (const float *) snm.w->data, (const float *) snm.x->data,
                (const float *) snm.shexp_out->data, (const float *) snm.moe_out->data,
                (const float *) snm.residual->data, (const float *) snm.norm_w->data,
                (float *) snm.dst_res->data, (float *) snm.dst_norm->data,
                (int) snm.w->ne[0], snm.eps);
            return 6;
        }
    }

    // WAVE 20B (GGML_HIP_SHEXP_GATE_FUSE=1): 4-op shared-expert tail fusion
    // MUL_MAT(w_shexp[E,1], x[E,T]) -> SIGMOID -> MUL(shexp_out[E,T]) -> ADD(moe_out[E,T]) in 1 launch.
    if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes) {
        ggml_cuda_shexp_gate_match sm;
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int out_idx = i + 3;
        if (ggml_cuda_match_shexp_gate_fuse(cgraph, i, cc, sm) &&
            (((uintptr_t) sm.w->data) & 15u) == 0 && (((uintptr_t) sm.x->data) & 15u) == 0 &&
            (((uintptr_t) sm.shexp_out->data) & 15u) == 0 && (((uintptr_t) sm.moe_out->data) & 15u) == 0 &&
            (((uintptr_t) sm.dst->data) & 15u) == 0 &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, &out_idx, 1)) {
            k_shexp_gate_mul_add_f32<<<(unsigned) sm.x->ne[1], 256, 0, cuda_ctx->stream()>>>(
                (const float *) sm.w->data, (const float *) sm.x->data,
                (const float *) sm.shexp_out->data, (const float *) sm.moe_out->data,
                (float *) sm.dst->data, (int) sm.w->ne[0]);
            return 3;
        }
    }
#endif

    // WAVE 12B (GGML_HIP_Q8_MF6_GLU_M1=1): zero-split-K fused stage-packed Q8_0 gate+up+SwiGLU for M == 1.
    // Handles both (gate, up) and (up, gate) topological orders; graph_optimize adds add_alloc_dep(src1, glu)
    // so glu never aliases src1.
    if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { i + 2 })) {
        ggml_tensor * glu  = cgraph->nodes[i + 2];
        ggml_tensor * gate = glu->src[0];
        ggml_tensor * up   = glu->src[1];
        const bool order_ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                              (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
        const int out_idx = i + 2;
        if (order_ok && ggml_cuda_q8_mf6_gate_up_glu_supported(up, gate, glu) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out_idx, 1)) {
            ggml_cuda_q8_mf6_gate_up_glu(*cuda_ctx, up->src[0], gate->src[0], up->src[1], glu);
            return 2;
        }
    }

#if defined(GGML_USE_HIP)
    // WAVE 17A: prefer four siblings, then split-qkv/z + BF16, then two packed.
    if (node->op == GGML_OP_MUL_MAT) {
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        for (int count : {4, 3, 2}) {
            if (i + count > cgraph->n_nodes) { continue; }
            ggml_tensor * b = cgraph->nodes[i + 1];
            ggml_tensor * c = count >= 3 ? cgraph->nodes[i + 2] : nullptr;
            ggml_tensor * d = count == 4 ? cgraph->nodes[i + 3] : nullptr;
            const int out_idxs[] = {i, i + 1, i + 2, i + 3};
            if (ggml_cuda_q8mf_quad_w17a_supported(node, b, c, d, cc) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, out_idxs, count) &&
                ggml_cuda_q8mf_quad_w17a_try(*cuda_ctx, node, b, c, d)) {
                return count - 1;
            }
        }
    }
    // WAVE 16B: allow pair-before-main as well as main-before-pair.
    if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes) {
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int out_idxs[3] = { i, i + 1, i + 2 };
        for (int m : {0, 2}) {
            ggml_tensor * main = cgraph->nodes[i + m];
            ggml_tensor * b = cgraph->nodes[i + (m == 0 ? 1 : 0)];
            ggml_tensor * c = cgraph->nodes[i + (m == 0 ? 2 : 1)];
            if (ggml_cuda_q8mf_triple_w16a_supported(main, b, c, cc, true) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_idxs, 3) &&
                ggml_cuda_q8mf_triple_w16a_try(*cuda_ctx, main, b, c, true)) {
                return 2;
            }
        }
    }
    // Qwen4's merged BF16 beta/alpha is one physical output with two downstream views.
    if (node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes) {
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int out_idxs[2] = {i, i + 1};
        if (ggml_cuda_q8mf_bf16_w16b_supported(node, cgraph->nodes[i + 1], cc) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_idxs, 2) &&
            ggml_cuda_q8mf_bf16_w16b_try(*cuda_ctx, node, cgraph->nodes[i + 1])) {
            return 1;
        }
    }

    // WAVE 16A: piggyback the adjacent natural sibling pair on its packed GEMV.
    if (node->op == GGML_OP_MUL_MAT && i + 2 < cgraph->n_nodes) {
        const int out_idxs[3] = { i, i + 1, i + 2 };
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        if (ggml_cuda_q8mf_triple_w16a_supported(node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cc) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, out_idxs, 3) &&
            ggml_cuda_q8mf_triple_w16a_try(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
            return 2;
        }
    }

    // WAVE 23C (GGML_HIP_Q8_M1_PAIR=1): fuse two adjacent small-N (N <= 512) natural-Q8_0 M==1 MUL_MAT ops
    // sharing the same src1 (e.g. ssm_alpha+ssm_beta on 35B/27B, attn_k+attn_v on 35B) into 1 launch (grid.y=2).
    if (node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT) {
        ggml_tensor * mm0 = cgraph->nodes[i];
        ggml_tensor * mm1 = cgraph->nodes[i + 1];
        const bool is_glu_pair = i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
            ((cgraph->nodes[i + 2]->src[0] == mm0 && cgraph->nodes[i + 2]->src[1] == mm1) ||
             (cgraph->nodes[i + 2]->src[0] == mm1 && cgraph->nodes[i + 2]->src[1] == mm0));
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int out_idxs[2] = { i, i + 1 };
        if (!is_glu_pair &&
            ggml_cuda_q8_m1_pair_supported(mm0, mm1, cc) &&
            !ggml_cuda_q8ip_is_packed(mm0->src[0]) && !ggml_cuda_q8ip_is_packed(mm1->src[0]) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_idxs, 2) &&
            ggml_cuda_q8_m1_pair_try(*cuda_ctx, mm0, mm1)) {
            return 1;
        }
        // WAVE 25A (GGML_HIP_MMVF_M1_PAIR=1): fuse two adjacent small-N M==1 F32/F16/BF16 MUL_MAT sharing src1.
        if (!is_glu_pair &&
            ggml_cuda_mmvf_cdna_m1_pair_supported(mm0, mm1, cc) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_idxs, 2) &&
            ggml_cuda_mmvf_cdna_m1_pair_try(*cuda_ctx, mm0, mm1)) {
            return 1;
        }
    }
#endif

    // AK-RF-27B-TAIL-FUSE-2 G2: FFN SwiGLU folded into the down-proj q8mf6 pre-pass (GGML_CUDA_AK_TF2_G2=1, default off)
    if (node->op == GGML_OP_GLU && ggml_cuda_ak_tf2_enabled(2) && i + 1 < cgraph->n_nodes &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 1 }) &&
        ggml_cuda_q8_mf6_glu_supported(node, cgraph->nodes[i + 1])) {
        ggml_cuda_q8_mf6_glu(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // GGML_HIP_Q4_MF (default off): adjacent MUL_MATs with the same src1 (ffn_up, ffn_gate) share one activation pre-pass. They
    // still run in graph order and src1 is only read before the first write, so no output can clobber an input.
    if (node->op == GGML_OP_MUL_MAT && node->src[1]->ne[1] > 1 && i + 1 < cgraph->n_nodes && !nodes_fused[i + 1] &&
        (cgraph->nodes[i + 1]->flags & GGML_TENSOR_FLAG_COMPUTE) && cuda_ctx->stream_context().concurrent_events.empty()) {
        ggml_tensor * mm1 = cgraph->nodes[i + 1];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        if (ggml_cuda_q4_mf_pair_eligible(node, mm1, cc)) {
            ggml_cuda_log_mul_mat_route("Q4_MF_PAIR", node->src[0], node->src[1], node, cc, node->src[1]->ne[1]);
            ggml_cuda_log_mul_mat_route("Q4_MF_PAIR", mm1->src[0],  mm1->src[1],  mm1,  cc, mm1->src[1]->ne[1]);
            ggml_cuda_mul_mat_q4_mf(*cuda_ctx, node->src[1], node, mm1);
            return 1;
        }
    }

    // PR #30489: fuse GLU into the Q8_1 activation quantization of prefill MMQ (MUL_MAT / MUL_MAT_ID)
    if (node->op == GGML_OP_GLU && cuda_ctx->stream_context().concurrent_events.empty()) {
        ggml_tensor * glu = cgraph->nodes[i];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int j_end = std::min(i + 8, cgraph->n_nodes);
        for (int j = i + 1; j < j_end; ++j) {
            ggml_tensor * dst = cgraph->nodes[j];
            if (dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            if (dst->src[1] != glu || ggml_is_empty(dst)) {
                continue;
            }
            const int idxs[2] = { i, j };
            const ggml_op ops[2] = { GGML_OP_GLU, dst->op };
            const int out_nodes[1] = { j };
            if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 2, ops, out_nodes, 1) ||
                !ggml_cuda_should_fuse_glu_mmq(glu, dst, cc)) {
                break;
            }
            bool output_safe = true;
            for (int k = i + 1; k < j && output_safe; ++k) {
                output_safe = !ggml_cuda_tensors_overlap(dst, cgraph->nodes[k]);
                for (int s = 0; s < GGML_MAX_SRC && output_safe; ++s) {
                    const ggml_tensor * src = cgraph->nodes[k]->src[s];
                    output_safe = src == nullptr || !ggml_cuda_tensors_overlap(dst, src);
                }
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    for (const ggml_tensor * src : { dst->src[0], dst->src[2] }) {
                        if (src && ggml_cuda_tensors_overlap(src, cgraph->nodes[k])) {
                            output_safe = false;
                        }
                    }
                }
            }
            if (output_safe) {
                if (dst->op == GGML_OP_MUL_MAT && ggml_cuda_q4_mf_eligible(dst->src[0], glu, dst, cc)) {
                    ggml_cuda_log_mul_mat_route("Q4_MF_GLU", dst->src[0], glu, dst, cc, glu->ne[1]);
                    ggml_cuda_mul_mat_q4_mf(*cuda_ctx, glu, dst, nullptr, /*fuse_glu =*/ true);
                    nodes_fused[i] = true;
                    nodes_fused[j] = true;
                    break;
                }
                static std::atomic<int> n_glu_mmq_log{0};
                if (n_glu_mmq_log.fetch_add(1, std::memory_order_relaxed) == 0) {
                    fprintf(stderr, "[GGML_HIP_GLU_MMQ] fused GLU(%d)+%s into quantize_mmq_q8_1 (ne0=%lld ne1=%lld ne2=%lld)\n",
                        (int) ggml_get_glu_op(glu), ggml_op_name(dst->op),
                        (long long) glu->ne[0], (long long) glu->ne[1], (long long) glu->ne[2]);
                }
                ggml_cuda_mul_mat_q(*cuda_ctx, dst->src[0], glu, dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr, dst, true);
                nodes_fused[i] = true;
                nodes_fused[j] = true;
            }
            break;
        }
    }

    // AK-ASM-H14: rms_norm + mul + rope [+ view + set_rows] (GGML_CUDA_AK_H14=0 disables)
    if (node->op == GGML_OP_RMS_NORM) {
        const int n_skip = ggml_cuda_ak_h14_try(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                if (args.prob_bias) {
                    bias = cgraph->nodes[i_probs + 2]->src[1];
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                            GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 4;
                } else {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                    out_nodes[0] = i_probs + 3;
                }
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                 args.norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                 GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {
                    if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                        ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                        return ops.size() - 1;
                    }
                    // C16-TOPK-STAGE: stage the logits so the multi-row fused kernel cannot read what it writes
                    if (ggml_cuda_topk_moe_stage_enabled() && logits->type == GGML_TYPE_F32 && ggml_is_contiguous(logits) &&
                            ggml_cuda_topk_moe_only_logits_overlap(cgraph, i, ops.size(), out_nodes, 2, logits)) {
                        ggml_cuda_pool_alloc<float> staged(cuda_ctx->pool(), ggml_nelements(logits));
                        CUDA_CHECK(cudaMemcpyAsync(staged.get(), logits->data, ggml_nbytes(logits),
                                                   cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
                        ggml_tensor logits_staged = *logits;
                        logits_staged.data = staged.get();
                        static std::atomic<bool> stage_logged{false};
                        if (!stage_logged.exchange(true)) {
                            GGML_LOG_WARN("%s: C16-TOPK-STAGE staged-logits topk-moe fusion active (rows=%lld)\n",
                                          __func__, (long long) ggml_nrows(logits));
                            fprintf(stderr, "%s: C16-TOPK-STAGE staged-logits topk-moe fusion active (rows=%lld)\n",
                                    __func__, (long long) ggml_nrows(logits));
                        }
                        ggml_cuda_op_topk_moe(*cuda_ctx, &logits_staged, weights, ids, clamp, scale, bias, args);
                        return ops.size() - 1;
                    }
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

#if defined(GGML_USE_HIP)
    // WAVE 32I: RMS_NORM + MUL + ROPE_MULTI [+ FWHT] + SET_ROWS(K) [+ SET_ROWS(V)] in one launch
    // (GGML_HIP_ROPE_SETROWS_W32I, default ON, =0 disables). Must run at the RMS_NORM: Wave 25C below consumes the ROPE, so
    // the ROPE + VIEW + SET_ROWS matchers never see it. Only no-op view nodes are stepped over, so absorbing the later
    // SET_ROWS reorders nothing. V is absorbed too: K alone would only undo the Wave 26B K+V pairing on F16.
    if (node->op == GGML_OP_RMS_NORM && i + 4 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
        cgraph->nodes[i + 2]->op == GGML_OP_ROPE && cuda_ctx->stream_context().concurrent_events.empty()) {
        static const bool w32i_on = [] {
            const char * e = getenv("GGML_HIP_ROPE_SETROWS_W32I");
            return e == nullptr || atoi(e) != 0;
        }();
        ggml_tensor * mul_n  = cgraph->nodes[i + 1];
        ggml_tensor * rope_n = cgraph->nodes[i + 2];
        if (w32i_on && (mul_n->src[0] == node) != (mul_n->src[1] == node) && rope_n->src[0] == mul_n) {
            constexpr int max_chain = 12;
            int           idxs[max_chain] = { i, i + 1, i + 2 };
            enum ggml_op  ops[max_chain]  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
            int           n_chain = 3;
            ggml_tensor * tail    = rope_n;
            ggml_tensor * fwht_n  = nullptr;
            ggml_tensor * sr_k    = nullptr;
            int           k_idx   = -1;
            for (int j = i + 3; j < cgraph->n_nodes && n_chain < max_chain; ++j) {
                ggml_tensor * n = cgraph->nodes[j];
                if (ggml_cuda_is_view_or_noop(n)) {
                    if (n->src[0] != tail) {
                        continue;   // e.g. the RESHAPE that merges the cache streams
                    }
                } else if (nodes_fused[j]) {
                    break;
                } else if (n->op == GGML_OP_MUL_MAT && fwht_n == nullptr && n->src[1] == tail &&
                           ggml_get_op_params_i32(n, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
                    fwht_n = n;
                } else if (n->op == GGML_OP_SET_ROWS && n->src[0] == tail) {
                    sr_k  = n;
                    k_idx = j;
                } else {
                    break;
                }
                idxs[n_chain] = j;
                ops[n_chain]  = n->op;
                ++n_chain;
                tail = n;
                if (sr_k != nullptr) {
                    break;
                }
            }
            if (sr_k != nullptr && ggml_can_fuse_subgraph_ext(cgraph, idxs, n_chain, ops, &k_idx, 1)) {
                const ggml_tensor * w = mul_n->src[0] == node ? mul_n->src[1] : mul_n->src[0];
                const ggml_tensor * k_reads[4] = { node->src[0], w, rope_n->src[1], sr_k->src[1] };
                bool k_ok = true;
                for (const ggml_tensor * t : k_reads) {
                    k_ok = k_ok && !ggml_cuda_tensors_overlap(sr_k, t);
                }

                // V: the next node that does any work
                int v_idx = k_idx + 1;
                while (v_idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[v_idx])) {
                    ++v_idx;
                }
                ggml_tensor * sr_v = nullptr;
                if (k_ok && v_idx < cgraph->n_nodes && cgraph->nodes[v_idx]->op == GGML_OP_SET_ROWS &&
                    (cgraph->nodes[v_idx]->flags & GGML_TENSOR_FLAG_COMPUTE) && !nodes_fused[v_idx]) {
                    sr_v = cgraph->nodes[v_idx];
                    bool v_ok = !ggml_cuda_tensors_overlap(sr_v, sr_k) &&
                                !ggml_cuda_tensors_overlap(sr_k, sr_v->src[0]) &&
                                !ggml_cuda_tensors_overlap(sr_k, sr_v->src[1]) &&
                                !ggml_cuda_tensors_overlap(sr_v, sr_v->src[0]) &&
                                !ggml_cuda_tensors_overlap(sr_v, sr_v->src[1]);
                    // V must not be derived from a tensor this fusion no longer materializes
                    for (int c = 0; c < n_chain - 1; ++c) {
                        v_ok = v_ok && !ggml_cuda_tensors_overlap(cgraph->nodes[idxs[c]], sr_v->src[0]);
                    }
                    for (const ggml_tensor * t : k_reads) {
                        v_ok = v_ok && !ggml_cuda_tensors_overlap(sr_v, t);
                    }
                    if (!v_ok) {
                        sr_v = nullptr;
                    }
                }
                if (sr_v != nullptr &&
                    ggml_cuda_op_norm_rope_set_rows_w32i(*cuda_ctx, node, mul_n, rope_n, fwht_n, sr_k, sr_v)) {
                    return v_idx - i;
                }
                if (k_ok && ggml_cuda_op_norm_rope_set_rows_w32i(*cuda_ctx, node, mul_n, rope_n, fwht_n, sr_k, nullptr)) {
                    return k_idx - i;
                }
            }
        }
    }
#endif // GGML_USE_HIP

    // AK-RF-27B-TAIL-FUSE-2 G6: multi-section (M/IM)RoPE + view + set_rows into the KV cache in one launch
    // (GGML_CUDA_AK_TF2_G6=1, default off; upstream fuses only the norm / neox modes)
    if (node->op == GGML_OP_ROPE && ggml_cuda_ak_tf2_enabled(6) && i + 2 < cgraph->n_nodes &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 2 })) {
        ggml_tensor * rope     = node;
        ggml_tensor * view     = cgraph->nodes[i + 1];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];
        const int     mode     = ((const int32_t *) rope->op_params)[2];
        const bool    mrope    = (mode & GGML_ROPE_TYPE_MROPE) && mode != GGML_ROPE_TYPE_VISION;
        if (mrope && view->src[0] == rope && set_rows->src[0] == view && rope->src[0]->ne[3] == 1 &&
            rope->type == GGML_TYPE_F32 && rope->src[0]->type == GGML_TYPE_F32 &&
            (set_rows->type == GGML_TYPE_F32 || set_rows->type == GGML_TYPE_F16) &&
            set_rows->src[1]->type == GGML_TYPE_I64 && ggml_is_contiguous(view) &&
            view->ne[0] == rope->ne[0] * rope->ne[1] && set_rows->ne[0] == view->ne[0] &&
            set_rows->nb[0] == ggml_type_size(set_rows->type) && set_rows->nb[1] % ggml_type_size(set_rows->type) == 0 &&
            ggml_nrows(view) == rope->ne[2]) {
            ggml_cuda_ak_tf2_note(6, "mrope+view+set_rows");
            ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
            return 2;
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

#if defined(GGML_USE_HIP)
    // WAVE 26B: K + V [+ indexer K] SET_ROWS of one layer in ONE launch (GGML_HIP_SET_ROWS_PAIR, default ON, =0 disables).
    // build_attn emits SET_ROWS(K), [VIEW/RESHAPE of v_cur], SET_ROWS(V): only no-op view nodes sit between, so running
    // the later SET_ROWS at this position changes no data dependency. Bit-exact: identical per-element cast/store.
    if (node->op == GGML_OP_SET_ROWS) {
        static const bool set_rows_pair_on = [] {
            const char * e = getenv("GGML_HIP_SET_ROWS_PAIR");
            return e == nullptr || atoi(e) != 0;
        }();
        if (set_rows_pair_on) {
            ggml_tensor * grp[GGML_CUDA_SET_ROWS_MULTI_MAX] = { node };
            int n_grp = 1;
            int last  = i;
            int j     = i + 1;
            while (n_grp < GGML_CUDA_SET_ROWS_MULTI_MAX) {
                while (j < cgraph->n_nodes && j < last + 8 && ggml_cuda_is_view_or_noop(cgraph->nodes[j]) &&
                       cgraph->nodes[j]->op != GGML_OP_SET_ROWS) {
                    ++j;
                }
                if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_SET_ROWS) {
                    break;
                }
                ggml_tensor * cand = cgraph->nodes[j];
                if (!ggml_cuda_set_rows_multi_supported(node, cand)) {
                    break;
                }
                bool indep = true;
                for (int k = 0; k < n_grp && indep; ++k) {
                    // cand must not read anything an earlier member writes, nor write what a member reads/writes
                    if (cand->src[0] == grp[k] || cand->src[1] == grp[k] ||
                        cand->src[0]->view_src == grp[k] || cand->src[1]->view_src == grp[k] ||
                        ggml_cuda_tensors_overlap(cand->src[0], grp[k]) || ggml_cuda_tensors_overlap(cand->src[1], grp[k]) ||
                        ggml_cuda_tensors_overlap(cand, grp[k]) ||
                        ggml_cuda_tensors_overlap(cand, grp[k]->src[0]) || ggml_cuda_tensors_overlap(cand, grp[k]->src[1])) {
                        indep = false;
                    }
                }
                if (!indep) {
                    break;
                }
                grp[n_grp++] = cand;
                last = j;
                ++j;
            }
            if (n_grp >= 2 && ggml_cuda_op_set_rows_multi(*cuda_ctx, grp, n_grp)) {
                return last - i;
            }
        }
    }
#endif // GGML_USE_HIP

#if defined(GGML_USE_HIP)
    // WAVE 24B-1: Fused FWHT (MUL_MAT with GGML_HINT_SRC0_IS_HADAMARD) + RESHAPE + VIEW + [optional RESHAPE] + SET_ROWS(Q8_0).
    // Default (=1) targets decode/verify hadamard_n==64 (el_w=1, 4.79us vs 9.16us unfused, 1.91x faster);
    // hadamard_n>=128 (el_w>=2) or prefill n_tokens>32 stays on unfused fwht + w32 unless =2.
    if (node->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        static const int fwht_sr_mode = [] {
            const char * e = getenv("GGML_HIP_FWHT_SET_ROWS_FUSE");
            return e == nullptr ? 1 : atoi(e);
        }();
        if (fwht_sr_mode != 0) {
            const int hadamard_n = (int) node->ne[0];
            const bool n_ok = (fwht_sr_mode >= 2)
                ? (hadamard_n == 64 || hadamard_n == 128 || hadamard_n == 256 || hadamard_n == 512)
                : (hadamard_n == 64);
            if (n_ok && ggml_are_same_shape(node->src[1], node)) {
                ggml_tensor * reshape_out = nullptr;
                ggml_tensor * view_out    = nullptr;
                ggml_tensor * set_rows    = nullptr;
                int           skip_nodes  = 0;
                if (i + 3 < cgraph->n_nodes &&
                    ggml_can_fuse_subgraph(cgraph, i,
                        { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, { i + 3 })) {
                    reshape_out = cgraph->nodes[i + 1];
                    view_out    = cgraph->nodes[i + 2];
                    set_rows    = cgraph->nodes[i + 3];
                    skip_nodes  = 3;
                } else if (i + 4 < cgraph->n_nodes &&
                    ggml_can_fuse_subgraph(cgraph, i,
                        { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_SET_ROWS }, { i + 4 }) &&
                    cgraph->nodes[i + 4]->view_src == cgraph->nodes[i + 3]) {
                    reshape_out = cgraph->nodes[i + 1];
                    view_out    = cgraph->nodes[i + 2];
                    set_rows    = cgraph->nodes[i + 4];
                    skip_nodes  = 4;
                }
                if (set_rows != nullptr &&
                    reshape_out->src[0] == node &&
                    view_out->src[0] == reshape_out &&
                    ggml_is_contiguous(view_out) && view_out->view_offs == 0 &&
                    (fwht_sr_mode >= 2 || view_out->ne[1] <= 32) &&
                    set_rows->src[0] == view_out &&
                    set_rows->type == GGML_TYPE_Q8_0 &&
                    node->src[1]->data != set_rows->data) {
                    if (ggml_cuda_op_fwht_set_rows_q8_0(*cuda_ctx, node->src[1], set_rows->src[1], set_rows, hadamard_n)) {
                        return skip_nodes;
                    }
                }
            }
        }
    }

    // WAVE 28D (GGML_HIP_QSA_SCORE_FUSE, default ON): qwen4exp QSA indexer scoring chain, 13 nodes / 8 launches -> 2.
    if (node->op == GGML_OP_MUL_MAT) {
        if (const int skip = ggml_cuda_try_qsa_score_fuse(*cuda_ctx, cgraph, i)) {
            return skip;
        }
    }

    // WAVE 33X (GGML_HIP_QSA_IDXFUSE_W33X, default OFF): the same chain after the GEMM, for the prefill shapes 28D leaves.
    if (node->op == GGML_OP_UNARY) {
        if (const int skip = ggml_cuda_try_qsa_indexer_fuse(*cuda_ctx, cgraph, i)) {
            return skip;
        }
    }

#if defined(GGML_USE_HIP)
    // WAVE 18B-FA (GGML_HIP_FA_SIGMOID_W18B, default 1): FLASH_ATTN_EXT -> RESHAPE -> [VIEW(gate)] -> CONT(gate) ->
    // UNARY(SIGMOID) -> MUL. The D == 256 split-KV combine (launch_fattn, parallel_blocks > 1, CDNA2) writes
    // sigmoid(gate) * attn straight into the MUL output (+ WAVE 24B-2's Q8_1 out-proj preq). If the selected FA path
    // did not consume the epilogue (parallel_blocks == 1, GQA verify, rows-gather, stream-k, other D, ...), FA has
    // already written its own output normally and the gate ops run exactly as before (24B-2, else node by node).
    if (node->op == GGML_OP_FLASH_ATTN_EXT && i + 4 < cgraph->n_nodes) {
        static const bool fa_sig_on = [] {
            const char * e = getenv("GGML_HIP_FA_SIGMOID_W18B");
            return e == nullptr || atoi(e) != 0;
        }();
        static const bool fa_sig_gate24_on = [] {
            const char * e = getenv("GGML_HIP_GATE_SIGMOID_FUSE");
            return e == nullptr || atoi(e) != 0;
        }();
        static const bool fa_sig_preq_on = [] {
            const char * e = getenv("GGML_HIP_OUTPROJ_PREQ");
            return e == nullptr || atoi(e) != 0;
        }();
        int n_ops = 0;
        if (fa_sig_on && node->src[0] != nullptr && node->src[0]->ne[0] == 256 &&
                cuda_ctx->curr_stream_no == 0 && GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
            if (ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_FLASH_ATTN_EXT, GGML_OP_RESHAPE, GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL }, { i + 4 })) {
                n_ops = 5;
            } else if (i + 5 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_VIEW &&
                    cgraph->nodes[i + 3]->src[0] == cgraph->nodes[i + 2]) {
                // WAVE 28F: the gate VIEW's view_src is the Q|gate projection (outside the subgraph, not a weight), so
                // ggml_can_fuse_subgraph rejects any list containing it -> 18B/21C/26A never armed. The VIEW is a no-op
                // read of an already-computed tensor: check the five compute nodes only, VIEW handled by topo_ok below.
                const int       idxs[5]   = { i, i + 1, i + 3, i + 4, i + 5 };
                const ggml_op   ops5[5]   = { GGML_OP_FLASH_ATTN_EXT, GGML_OP_RESHAPE, GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
                const int       outs[1]   = { i + 5 };
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops5, outs, 1)) {
                    n_ops = 6;
                }
            }
        }
        if (n_ops != 0) {
            ggml_tensor * fa_n    = node;
            ggml_tensor * resh_n  = cgraph->nodes[i + 1];
            ggml_tensor * cont_n  = cgraph->nodes[i + n_ops - 3];
            ggml_tensor * unary_n = cgraph->nodes[i + n_ops - 2];
            ggml_tensor * mul_n   = cgraph->nodes[i + n_ops - 1];
            const ggml_tensor * gate_v = cont_n->src[0];
            const ggml_tensor * view_n = n_ops == 6 ? cgraph->nodes[i + 2] : nullptr;
            const bool topo_ok =
                resh_n->src[0] == fa_n && unary_n->src[0] == cont_n &&
                ggml_get_unary_op(unary_n) == GGML_UNARY_OP_SIGMOID &&
                ((mul_n->src[0] == resh_n && mul_n->src[1] == unary_n) ||
                 (mul_n->src[1] == resh_n && mul_n->src[0] == unary_n)) &&
                gate_v != nullptr && (view_n == nullptr || gate_v == view_n);
            if (topo_ok &&
                    fa_n->type == GGML_TYPE_F32 && gate_v->type == GGML_TYPE_F32 && mul_n->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(fa_n) && ggml_is_contiguous(mul_n) &&
                    gate_v->nb[0] == sizeof(float) && gate_v->ne[3] == 1 &&
                    (gate_v->nb[1] % sizeof(float)) == 0 && (gate_v->nb[2] % sizeof(float)) == 0 &&
                    gate_v->ne[0] == fa_n->ne[0] && gate_v->ne[1] == fa_n->ne[1] &&
                    gate_v->ne[2] == fa_n->ne[2]*fa_n->ne[3] &&
                    ggml_nelements(mul_n) == ggml_nelements(fa_n) && ggml_nelements(gate_v) == ggml_nelements(fa_n)) {
                const uintptr_t dst_lo  = (uintptr_t) mul_n->data;
                const uintptr_t dst_hi  = dst_lo + ggml_nbytes(mul_n);
                const uintptr_t gate_lo = (uintptr_t) gate_v->data;
                const uintptr_t gate_hi = gate_lo + ggml_nbytes(gate_v);
                if (dst_hi <= gate_lo || gate_hi <= dst_lo) {
                    ggml_cuda_fa_sigmoid_epi & epi = g_fa_sigmoid_epi;
                    epi           = {};
                    epi.fa        = fa_n;
                    epi.gate      = (const float *) gate_v->data;
                    epi.out       = (float *) mul_n->data;
                    epi.ne0       = gate_v->ne[0];
                    epi.ne1       = gate_v->ne[1];
                    epi.ne2       = gate_v->ne[2];
                    epi.s1        = (int64_t) (gate_v->nb[1] / sizeof(float));
                    epi.s2        = (int64_t) (gate_v->nb[2] / sizeof(float));
                    epi.want_preq = fa_sig_preq_on && gate_v->ne[2] == 1;
                    if (!ggml_cuda_qsa_sparse_try(*cuda_ctx, fa_n)) {
                        ggml_cuda_flash_attn_ext(*cuda_ctx, fa_n);
                    }
                    const bool consumed = epi.consumed;
                    epi = {};
                    if (!consumed) {
                        // FA wrote fa_n->data normally: run the gate tail exactly as the unfused schedule would.
                        cuda_ctx->q8_m1_preq_invalidate_if_overlap(fa_n->data, ggml_nbytes(fa_n));
                        if (!(fa_sig_gate24_on && ggml_cuda_op_cont_sigmoid_mul(*cuda_ctx, cont_n, unary_n, mul_n))) {
                            for (ggml_tensor * t : { cont_n, unary_n, mul_n }) {
                                GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, t));
                                cuda_ctx->q8_m1_preq_invalidate_if_overlap(t->data, ggml_nbytes(t));
                            }
                        }
                    }
                    return n_ops - 1;
                }
            }
        }
    }
#endif // defined(GGML_USE_HIP)

    // WAVE 24B-2: Fused CONT(strided 3D F32 view) + UNARY(SIGMOID) + MUL (eliminates cpy_scalar on Qwen3.5 full-attn gate).
    if (node->op == GGML_OP_CONT && i + 2 < cgraph->n_nodes) {
        static const bool gate_sig_on = [] {
            const char * e = getenv("GGML_HIP_GATE_SIGMOID_FUSE");
            return e == nullptr || atoi(e) != 0;
        }();
        if (gate_sig_on &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL }, { i + 2 })) {
            ggml_tensor * unary_n = cgraph->nodes[i + 1];
            ggml_tensor * mul_n   = cgraph->nodes[i + 2];
            if (ggml_get_unary_op(unary_n) == GGML_UNARY_OP_SIGMOID &&
                unary_n->src[0] == node &&
                (mul_n->src[0] == unary_n || mul_n->src[1] == unary_n) &&
                node->src[0] != nullptr) {
                const uintptr_t dst_lo  = (uintptr_t) mul_n->data;
                const uintptr_t dst_hi  = dst_lo + ggml_nbytes(mul_n);
                const uintptr_t gate_lo = (uintptr_t) node->src[0]->data;
                const uintptr_t gate_hi = gate_lo + ggml_nbytes(node->src[0]);
                if (dst_hi <= gate_lo || gate_hi <= dst_lo) {
                    if (ggml_cuda_op_cont_sigmoid_mul(*cuda_ctx, node, unary_n, mul_n)) {
                        return 2;
                    }
                }
            }
        }
    }

    // WAVE 25D (GGML_HIP_GV_FWHT64_FUSE=1): Fuse FLASH_ATTN_EXT (GQA verify hd256) + RESHAPE + RESHAPE + FWHT<64>.
    // Runs exact wave64 FWHT<64> butterfly in registers inside gv7_merge_fwht64_kernel / gv_merge_fwht64_kernel.
    if (node->op == GGML_OP_FLASH_ATTN_EXT && i + 3 < cgraph->n_nodes) {
        static const bool gv_fwht_on = [] {
            const char * e = getenv("GGML_HIP_GV_FWHT64_FUSE");
            return e == nullptr || atoi(e) != 0;
        }();
        const int out_idx = i + 3;
        if (gv_fwht_on &&
            ggml_can_fuse_subgraph(cgraph, i,
                { GGML_OP_FLASH_ATTN_EXT, GGML_OP_RESHAPE, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + 3 }) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, &out_idx, 1)) {
            ggml_tensor * fa_node   = node;
            ggml_tensor * r1        = cgraph->nodes[i + 1];
            ggml_tensor * r2        = cgraph->nodes[i + 2];
            ggml_tensor * hadamard  = cgraph->nodes[i + 3];
            if (ggml_get_op_params_i32(hadamard, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
                hadamard->ne[0] == 64 &&
                r1->src[0] == fa_node && r2->src[0] == r1 && hadamard->src[1] == r2 &&
                fa_node->type == GGML_TYPE_F32 && hadamard->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(fa_node) && ggml_is_contiguous(r2) && ggml_is_contiguous(hadamard) &&
                ggml_nelements(fa_node) == ggml_nelements(hadamard) &&
                ggml_cuda_fattn_gqa_verify_applicable(cuda_ctx->device, fa_node)) {
                ggml_cuda_fattn_gqa_verify_set_fwht64_out((float *) hadamard->data);
                ggml_cuda_flash_attn_ext(*cuda_ctx, fa_node);
                if (!ggml_cuda_fattn_gqa_verify_take_fwht64_consumed()) {
                    // Fallback if a non-GV FA path ran (e.g. rows_gather chose VEC/MMA): run exact FWHT<64>.
                    GGML_ASSERT(ggml_cuda_op_fwht(*cuda_ctx, r2, hadamard));
                }
                return 3;
            }
        }
    }
#endif

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, &fusion_data)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, &fusion_data)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.gate      = gate_n->src[0];
            fusion_data.x_bias    = up_bias_tensor;
            fusion_data.gate_bias = gate_bias_tensor;
            fusion_data.glu_op    = ggml_get_glu_op(glu);

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, &fusion_data)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.gate   = gate->src[0];
            fusion_data.glu_op = ggml_get_glu_op(glu);

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, &fusion_data)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_try_mmid_clamp_swiglu(*cuda_ctx, cgraph, i)) {
        return 4;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node, &fusion_data)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node, &fusion_data)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

#if defined(GGML_USE_HIP)
    // WAVE 25C (GGML_HIP_NORM_ROPE_FUSE=1): Fuse RMS_NORM(256) + MUL(w) + ROPE_MULTI (F32->F32) into 1 wave64/head.
    if (node->op == GGML_OP_RMS_NORM && i + 2 < cgraph->n_nodes) {
        static const bool norm_rope_on = [] {
            const char * e = getenv("GGML_HIP_NORM_ROPE_FUSE");
            return e == nullptr || atoi(e) != 0;
        }();
        const int out_idx = i + 2;
        if (norm_rope_on &&
            ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, { i + 2 }) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out_idx, 1)) {
            ggml_tensor * mul_n  = cgraph->nodes[i + 1];
            ggml_tensor * rope_n = cgraph->nodes[i + 2];
            if ((mul_n->src[0] == node || mul_n->src[1] == node) &&
                rope_n->src[0] == mul_n &&
                ggml_cuda_op_rms_norm_mul_rope_multi_256(*cuda_ctx, node, mul_n, rope_n)) {
                return 2;
            }
        }
    }
#endif

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_tensor * mul_n = cgraph->nodes[i + 1];
        bool ran_tf3 = false;
        if (ggml_cuda_ak_tf3_norm_q8mf_enabled() && !cuda_ctx->ak_tf3_producers.empty()) {
            auto it = cuda_ctx->ak_tf3_producers.find(node);
            if (it != cuda_ctx->ak_tf3_producers.end() && !it->second.has_add &&
                it->second.mul_out == mul_n && it->second.prod_end == i + 1 &&
                it->second.act_scratch != nullptr && it->second.act_scratch->data != nullptr) {
                const ggml_tensor * a = node->src[0];
                const ggml_tensor * w = mul_n->src[0] == node ? mul_n->src[1] : mul_n->src[0];
                const bool alias_ok = !ggml_cuda_tensors_overlap(mul_n, w) &&
                    (!ggml_cuda_tensors_overlap(mul_n, a) || (mul_n->data == a->data && ggml_nbytes(mul_n) == ggml_nbytes(a)));
                if (alias_ok) {
                    const auto & plan = it->second;
                    const ggml_tensor * prod_tensors[4] = { a, w, mul_n, plan.act_scratch };
                    float * z_ptr[2] = { nullptr, nullptr };
                    int64_t z_s1[2]  = { 0, 0 };
                    int     z_N[2]   = { 0, 0 };
                    const ggml_tensor * z_ten[2] = { nullptr, nullptr };
                    int n_zero = 0;
                    for (size_t ci = 0; ci < plan.consumers.size() && n_zero < 2; ++ci) {
                        ggml_tensor * dst_c = plan.consumers[ci];
                        const int     idx_c = plan.consumer_idx[ci];
                        if (dst_c == nullptr || dst_c->data == nullptr || idx_c <= i + 1 || idx_c >= cgraph->n_nodes ||
                            cgraph->nodes[idx_c] != dst_c || !ggml_cuda_q8ip_mf_handles(dst_c->src[0], mul_n, dst_c)) {
                            continue;
                        }
                        bool safe = true;
                        for (const ggml_tensor * pt : prod_tensors) {
                            if (ggml_cuda_tensors_overlap(dst_c, pt)) { safe = false; break; }
                        }
                        for (int zk = 0; safe && zk < n_zero; ++zk) {
                            if (ggml_cuda_tensors_overlap(dst_c, z_ten[zk])) { safe = false; break; }
                        }
                        for (int m = i + 2; safe && m < idx_c; ++m) {
                            const ggml_tensor * mid = cgraph->nodes[m];
                            if (ggml_cuda_tensors_overlap(dst_c, mid)) { safe = false; break; }
                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                if (mid->src[s] != nullptr && ggml_cuda_tensors_overlap(dst_c, mid->src[s])) {
                                    safe = false;
                                    break;
                                }
                            }
                        }
                        if (safe) {
                            z_ten[n_zero] = dst_c;
                            z_ptr[n_zero] = (float *) dst_c->data;
                            z_s1[n_zero]  = dst_c->nb[1] / sizeof(float);
                            z_N[n_zero]   = (int) dst_c->ne[0];
                            cuda_ctx->ak_tf3_dst_zeroed.insert(dst_c);
                            n_zero++;
                        }
                    }
                    ggml_cuda_op_ak_tf3_norm_q8mf_fused(*cuda_ctx, nullptr, node, mul_n, (char *) plan.act_scratch->data,
                        z_ptr[0], z_s1[0], z_N[0], z_ptr[1], z_s1[1], z_N[1]);
                    cuda_ctx->ak_tf3_act_ready.insert(plan.act_scratch);
                    ran_tf3 = true;
                }
            }
        }
        if (!ran_tf3) {
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, mul_n);
        }
        return 1;
    }

    // [INK2-GDN-FUSION-AUDIT] SSM_CONV(+ADD)+SILU never went through ggml_cuda_check_fusion_memory_ranges, so an
    // aliased placement was neither rejected nor protected. Classify the fused output against the non-elided inputs:
    // no overlap -> fuse; the per-thread self-window placement -> fuse with the alias-safe register-window kernel;
    // anything else (incl. the contiguous out == conv window placement, a cross-thread hazard) -> run unfused.
    if (node->op == GGML_OP_SSM_CONV) {
        const bool add_silu = ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU });
        if (add_silu || ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
            ggml_tensor * add_n  = add_silu ? cgraph->nodes[i + 1] : nullptr;
            ggml_tensor * silu_n = cgraph->nodes[i + (add_silu ? 2 : 1)];
            const ggml_tensor * bias = add_n ? (add_n->src[0] == node ? add_n->src[1] : add_n->src[0]) : nullptr;
            const ggml_cuda_ssm_conv_alias alias = ggml_cuda_ssm_conv_classify_alias(node, bias, silu_n);
            if (alias == GGML_CUDA_SSM_CONV_ALIAS_UNSAFE) {
                ggml_cuda_ssm_conv_stats_add(GGML_CUDA_SSM_CONV_STAT_ALIAS_REJECT);
            } else {
                ggml_cuda_ssm_conv_stats_add(add_silu ? GGML_CUDA_SSM_CONV_STAT_HIT_ADD_SILU : GGML_CUDA_SSM_CONV_STAT_HIT_SILU);
                if (alias == GGML_CUDA_SSM_CONV_ALIAS_INPLACE_SAFE) {
                    ggml_cuda_ssm_conv_stats_add(GGML_CUDA_SSM_CONV_STAT_HIT_INPLACE);
                }
                ggml_cuda_op_ssm_conv(*cuda_ctx, node, add_n, silu_n);
                return add_silu ? 2 : 1;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_tensor * mul_node = cgraph->nodes[i + 1];
        bool emit_q8_1 = false;
#if defined(GGML_USE_HIP)
        if (ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 2 < cgraph->n_nodes) {
            const ggml_tensor * next = cgraph->nodes[i + 2];
            if (next->op == GGML_OP_MUL_MAT && next->src[1] == mul_node &&
                ggml_is_quantized(next->src[0]->type) && next->src[0]->type != GGML_TYPE_Q8_0) {
                emit_q8_1 = true;
            }
        }
#endif
        ggml_cuda_op_unary_mul_q8_1(*cuda_ctx, node, mul_node, emit_q8_1);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    ggml_cuda_ssm_conv_stats_on_graph_eval();   // INK2-GDN-FUSION-AUDIT: no-op unless GGML_HIP_SSM_CONV_FUSION_STATS=1
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            // AK-ASM-H13b: hyper-connection seam fusions (hc-fuse.cu). Single-stream graphs only.
            ggml_cuda_hc_plan hc_plan;
            cuda_ctx->hc_bf16_seams.clear();
            cuda_ctx->hc_post_gates.clear();
            // C26-GDN-SUBLAYER: 10-op GDN decode/verify sub-layer fusion (gdn-sublayer.cu). Single-stream graphs only.
            ggml_cuda_gdn_sublayer_plan gdn_sl_plan;
            // EVL-02 INK2-FUSE: Inkling-2 fused micro-kernels + SITU (inkling2-fuse.cu). Single-stream graphs only.
            ggml_cuda_ink2_plan ink2_plan;
            // S1-Q4-FUSE Track A: full qwen4exp hc mix/combine chains (qwen4-hc-fuse.cu). Plans FIRST; hc-fuse.cu skips
            // every chain touching a Track A node. Track C (qwen4-tail-fuse.cu) skips Track A + hc + GDN nodes.
            ggml_cuda_q4hc_plan q4hc_plan;
            ggml_cuda_q4t_plan  q4t_plan;
            // every node owned by a dedicated planner; the generic ggml_cuda_try_fuse look-ahead never crosses one
            ggml_cuda_qsa_elide_plan qsa_elide_plan;
            std::unordered_set<const ggml_tensor *> q4_claimed;
            std::vector<int> q4_next_claimed;
            if (stream_ctx.concurrent_events.empty()) {
                ggml_cuda_q4hc_fuse_plan(cgraph, q4hc_plan);
                for (const auto & kv : q4hc_plan.skip)    q4_claimed.insert(kv.first);
                for (const auto & kv : q4hc_plan.anchors) q4_claimed.insert(kv.first);
                ggml_cuda_hc_fuse_plan(cgraph, hc_plan, q4_claimed.empty() ? nullptr : &q4_claimed);
                ggml_cuda_gdn_sublayer_build_plan(cgraph, gdn_sl_plan, /*check_addresses=*/true);
                q4_claimed.insert(gdn_sl_plan.skip.begin(), gdn_sl_plan.skip.end());
                for (const auto & kv : gdn_sl_plan.anchors) q4_claimed.insert(kv.first);
                ggml_cuda_q4_tail_fuse_plan(cgraph, &hc_plan, q4t_plan, /*check_addresses=*/true,
                                            q4_claimed.empty() ? nullptr : &q4_claimed);
                q4_claimed.insert(hc_plan.skip.begin(), hc_plan.skip.end());
                for (const auto & kv : hc_plan.anchors) q4_claimed.insert(kv.first);
                q4_claimed.insert(q4t_plan.skip.begin(), q4t_plan.skip.end());
                for (const auto & kv : q4t_plan.anchors) q4_claimed.insert(kv.first);
                if (hc_plan.anchors.empty() && gdn_sl_plan.anchors.empty() && q4hc_plan.anchors.empty() &&
                    q4t_plan.anchors.empty()) {
                    ggml_cuda_ink2_fuse_plan(cgraph, ink2_plan, /*check_addresses=*/true);
                }
                if (ggml_cuda_bf16_seam_w29d_enabled()) {
                    for (const auto & kv : hc_plan.anchors) {
                        const auto & an = kv.second;
                        const ggml_tensor * u = an.b;
                        if (an.kind == HC_FUSE_MIX_TAIL && !q4_claimed.count(u) &&
                            ggml_hc_bf16_seam_eligible(cgraph, u)) {
                            cuda_ctx->hc_bf16_seams.emplace(u, false);
                            q4_claimed.insert(u);
                        }
                    }
                }
                // WAVE 28B-2: dead dense QSA mask chains (planned last; never touches nodes another planner owns)
                ggml_cuda_qsa_elide_build_plan(*cuda_ctx, cgraph, qsa_elide_plan, q4_claimed.empty() ? nullptr : &q4_claimed);
                q4_claimed.insert(qsa_elide_plan.skip.begin(), qsa_elide_plan.skip.end());
                for (const auto & kv : qsa_elide_plan.anchors) q4_claimed.insert(kv.first);
                for (const auto & kv : qsa_elide_plan.score_keys) q4_claimed.insert(kv.first);
                if (!q4_claimed.empty()) {
                    q4_next_claimed.assign(cgraph->n_nodes, cgraph->n_nodes);
                    for (int k = cgraph->n_nodes - 2; k >= 0; --k) {
                        q4_next_claimed[k] = q4_claimed.count(cgraph->nodes[k + 1]) ? k + 1 : q4_next_claimed[k + 1];
                    }
                }
            }

            std::vector<bool> nodes_fused(cgraph->n_nodes, false);
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (nodes_fused[i]) {
                    continue;
                }
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                if (!qsa_elide_plan.skip.empty() || !qsa_elide_plan.anchors.empty()) {
                    if (qsa_elide_plan.skip.count(node)) {
                        continue;  // WAVE 28B-2: dense QSA mask node, unread by the fused sparse FA
                    }
                    const auto qe_it = qsa_elide_plan.anchors.find(node);
                    if (qe_it != qsa_elide_plan.anchors.end()) {
#if defined(GGML_USE_HIP)
                        const auto sig_it = qsa_elide_plan.sigmoid_tails.find(node);
                        const int sig_n = sig_it == qsa_elide_plan.sigmoid_tails.end() ? 0 : sig_it->second;
                        ggml_cuda_fa_sigmoid_epi & epi = g_fa_sigmoid_epi;
                        if (sig_n) {
                            const ggml_tensor * gate = cgraph->nodes[i + sig_n - 3]->src[0];
                            epi = {};
                            epi.fa = node;
                            epi.gate = (const float *) gate->data;
                            epi.out = (float *) cgraph->nodes[i + sig_n - 1]->data;
                            epi.ne0 = gate->ne[0]; epi.ne1 = gate->ne[1]; epi.ne2 = gate->ne[2];
                            epi.s1 = gate->nb[1]/sizeof(float); epi.s2 = gate->nb[2]/sizeof(float);
                        }
#endif
                        const bool sparse = ggml_cuda_qsa_sparse_try(*cuda_ctx, node);
#if defined(GGML_USE_HIP)
                        const bool consumed = sig_n && epi.consumed;
                        float * sig_out = epi.out;
                        if (sig_n) epi = {};
                        if (consumed) {
                            cuda_ctx->q8_m1_preq_invalidate_if_overlap(sig_out, ggml_nbytes(node));
                            i += sig_n - 1;
                            continue;
                        }
#endif
                        if (!sparse) {
                            // fused path declined: materialize the elided mask in graph order, then dense FA
                            for (ggml_tensor * mn : qe_it->second) {
                                if (ggml_cuda_is_view_or_noop(mn) || (mn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                    continue;
                                }
                                GGML_ASSERT(ggml_cuda_compute_forward(*cuda_ctx, mn));
                                cuda_ctx->q8_m1_preq_invalidate_if_overlap(mn->data, ggml_nbytes(mn));
                            }
                            ggml_cuda_flash_attn_ext(*cuda_ctx, node);
                        }
                        cuda_ctx->q8_m1_preq_invalidate_if_overlap(node->data, ggml_nbytes(node));
                        continue;
                    }
                }

                if (!q4hc_plan.anchors.empty()) {
                    if (ggml_cuda_try_qwen4_hc_mix(*cuda_ctx, q4hc_plan, node) ||
                        ggml_cuda_try_qwen4_hc_combine(*cuda_ctx, q4hc_plan, node)) {
                        continue;  // Track A: elided, or anchor whose fused kernels were launched
                    }
                }

                if (!hc_plan.anchors.empty()) {
                    if (hc_plan.skip.count(node)) {
                        continue;  // elided into a later hc anchor
                    }
                    const auto hc_it = hc_plan.anchors.find(node);
                    if (hc_it != hc_plan.anchors.end()) {
                        cuda_ctx->q8_m1_preq_invalidate();
                        ggml_cuda_hc_fuse_run(*cuda_ctx, node, hc_it->second);
                        continue;
                    }
                }

                if (!q4t_plan.anchors.empty()) {
                    if (q4t_plan.skip.count(node)) {
                        continue;  // elided into a later Track C anchor
                    }
                    const auto q4t_it = q4t_plan.anchors.find(node);
                    if (q4t_it != q4t_plan.anchors.end()) {
                        cuda_ctx->q8_m1_preq_invalidate();
                        ggml_cuda_q4_tail_fuse_run(*cuda_ctx, node, q4t_it->second);
                        continue;
                    }
                }

                if (!gdn_sl_plan.anchors.empty()) {
                    if (gdn_sl_plan.skip.count(node)) {
                        continue;  // elided into a later GDN sub-layer anchor
                    }
                    const auto gdn_it = gdn_sl_plan.anchors.find(node);
                    if (gdn_it != gdn_sl_plan.anchors.end()) {
                        cuda_ctx->q8_m1_preq_invalidate();
                        ggml_cuda_gdn_sublayer_run(*cuda_ctx, gdn_it->second);
                        continue;
                    }
                }

                if (!ink2_plan.anchors.empty()) {
                    if (ink2_plan.skip.count(node)) {
                        continue;  // elided into a later Inkling-2 fused anchor
                    }
                    const auto ink2_it = ink2_plan.anchors.find(node);
                    if (ink2_it != ink2_plan.anchors.end()) {
                        cuda_ctx->q8_m1_preq_invalidate();
                        ggml_cuda_ink2_fuse_run(*cuda_ctx, ink2_it->second);
                        continue;
                    }
                }

                const void * pre_q8_src = cuda_ctx->q8_m1_preq_src_data;
                // S1-Q4-FUSE: bound the generic look-ahead to the next node claimed by A/B/C/hc so no multi-node
                // fusion absorbs a node a dedicated planner owns (all try_fuse matchers bound-check on n_nodes).
                const int q4_saved_n_nodes = cgraph->n_nodes;
                if (!q4_next_claimed.empty()) {
                    cgraph->n_nodes = q4_next_claimed[i];
                }
                int nodes_to_skip;
                const auto score_key = qsa_elide_plan.score_keys.find(node);
                if (score_key != qsa_elide_plan.score_keys.end()) {
                    nodes_to_skip = ggml_cuda_try_qsa_score_fuse(*cuda_ctx, cgraph, i, score_key->second);
                    GGML_ASSERT(nodes_to_skip > 0);
                } else {
                    nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i, nodes_fused);
                }
                cgraph->n_nodes = q4_saved_n_nodes;

                if (nodes_fused[i]) {
                    continue;
                }

                if (nodes_to_skip != 0) {
                    if (cuda_ctx->q8_m1_preq_src_data == pre_q8_src) {
                        for (int k = i; k <= i + nodes_to_skip; ++k) {
                            const ggml_tensor * fn = cgraph->nodes[k];
                            if (!ggml_cuda_is_view_or_noop(fn)) {
                                cuda_ctx->q8_m1_preq_invalidate_if_overlap(fn->data, ggml_nbytes(fn));
                            }
                        }
                    }
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                // MEAN_D1 invalidates before writing, then may publish a fresh prequant cache.
                if (node->op != GGML_OP_MEAN_D1 || cuda_ctx->q8_m1_preq_src_data != node->data) {
                    cuda_ctx->q8_m1_preq_invalidate_if_overlap(node->data, ggml_nbytes(node));
                }
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_tls_capture_depth--;
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        bool freshly_instantiated = false;
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            size_t mark = 0;
            if (ggml_cuda_graph_memlog_enabled()) { ggml_cuda_graph_memlog("pre-inst", &mark); }
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
            freshly_instantiated = true;
            if (ggml_cuda_graph_memlog_enabled()) { ggml_cuda_graph_memlog("post-inst", &mark); }
        }
        if (cuda_graph_update_required && !freshly_instantiated) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    cuda_ctx->graph_compute_epoch++; // scopes the FA asm mask classification cache (fattn-asm-gfx90a.cu)
    cuda_ctx->ak_tf3_act_ready.clear();
    cuda_ctx->ak_tf3_dst_zeroed.clear();
    cuda_ctx->mmq_scratch_ready.clear();

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // WAVE 19C-2 (GGML_HIP_GRAPH_FAST_REUSE=1): When the exact same reused cgraph (uid match) is already
        // captured with fa_asm_sig == 0 and matching fusion modes, skip the O(n_nodes) check_compability /
        // prepass walks (~170-245 us/tok) and launch the captured graph directly.
        static const bool fast_reuse_en = []() {
            const char * v = getenv("GGML_HIP_GRAPH_FAST_REUSE");
            return v == nullptr || atoi(v) != 0;
        }();
        const bool   sl_on  = ggml_cuda_gdn_sublayer_enabled();
        const char * ce     = sl_on ? getenv("GGML_HIP_GDN_SUBLAYER_CTAS") : nullptr;
        const int    c_env  = (ce != nullptr && (ce[0] == '1' || ce[0] == '2')) ? (ce[0] - '0') : 0;
        const char * ge     = sl_on ? getenv("GGML_HIP_GDN_ELIDE_GETROWS") : nullptr;
        const int    gr_env = (ge == nullptr || atoi(ge) != 0) ? 1 : 0;
        const char * q4_env = getenv("GGML_HIP_Q4_REUSE_FUSE");
        const int    q4_m   = (q4_env == nullptr || atoi(q4_env) != 0) ? 16 : 0;
        const int    sl_m   = (sl_on ? (1 | (c_env << 1) | (gr_env << 3)) : 0) | q4_m |
                              (ggml_q4_wave3b_enabled() ? 32 : 0) |
                              (ggml_gdn_sublayer_plan_detail::inplace_batch_enabled() ? 64 : 0);
        // bit 0 INK2; bits 1.. S1-Q4-FUSE Track A (GGML_HIP_Q4_HC_FUSE{,_Q8,_MAX_T}); bits 16.. Track C (GGML_HIP_Q4_TAIL_FUSE{,_MASK})
        // (Track B GGML_HIP_Q4_REUSE_FUSE is folded into sl_m bit 4)
        const int    ink2_m = (ggml_cuda_ink2_fuse_enabled() ? 1 : 0) | (ggml_cuda_q4hc_mode_sig() << 1) |
                              (ggml_cuda_q4_tail_fuse_mode_sig() << 16);

        if (fast_reuse_en && ggml_lever_enabled(GGML_LEVER_G5_GRAPH_FAST_REUSE) && graph->warmup_complete && graph->instance != nullptr &&
            cgraph->uid != 0 && cgraph->uid == graph->uid &&
            (int) graph->node_props.size() == cgraph->n_nodes &&
            graph->fa_asm_sig == 0 &&
            sl_m == graph->gdn_sublayer_mode &&
            ink2_m == graph->ink2_fuse_mode) {
            ggml_lever_record_fire(GGML_LEVER_G5_GRAPH_FAST_REUSE, 0);
            CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
            return GGML_STATUS_SUCCESS;
        }

        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            // AK-ASM-H5-PORT graph mode: classify every candidate FA node's mask now, outside capture (one stream sync),
            // so capture reuses the cached verdicts; a verdict change invalidates the captured kernargs.
            {
                const uint64_t fa_sig = ggml_cuda_fattn_asm_gfx90a_graph_prepass(*cuda_ctx, cgraph);
                if (fa_sig != graph->fa_asm_sig) {
                    graph->fa_asm_sig  = fa_sig;
                    properties_changed = true;
                }
            }
            // Invalidate capture when GDN geometry or Qwen4 reuse mode changes.
            if (sl_m != graph->gdn_sublayer_mode) {
                graph->gdn_sublayer_mode = sl_m;
                properties_changed       = true;
            }
            // EVL-02 INK2-FUSE: invalidate captured HIP graph if GGML_CUDA_INK2_FUSE mode changes.
            if (ink2_m != graph->ink2_fuse_mode) {
                graph->ink2_fuse_mode = ink2_m;
                properties_changed    = true;
            }

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
#if defined(GGML_USE_HIP)
                    // GPU-LEAK-1c: the stale executable can never be launched again (the next launch follows a capture).
                    // Previously it was kept and patched with cudaGraphExecUpdate at the next capture; on ROCm 6.2 the
                    // resources of an update/instantiate cycle are suspected not to be returned (E1 shape: +290 MiB per
                    // request on the v10 store build, 0 with graphs off; mechanism unconfirmed). Release it here, while it
                    // is idle, and re-instantiate from scratch.
                    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                    size_t mark = 0;
                    if (ggml_cuda_graph_memlog_enabled()) { ggml_cuda_graph_memlog("pre-release", &mark); }
                    graph->release_captured();
                    if (ggml_cuda_graph_memlog_enabled()) { ggml_cuda_graph_memlog("post-release", &mark); }
#endif // GGML_USE_HIP
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (ggml_cuda_q8ip_any() && (!use_cuda_graph || cuda_graph_update_required)) {
        ggml_cuda_q8ip_prepare_graph(cgraph, cuda_ctx->stream());
    }

    if (!use_cuda_graph || cuda_graph_update_required) {
        ggml_cuda_gdn_sublayer_prepare(*cuda_ctx, cgraph);
        ggml_cuda_mmid_compact_prepare(*cuda_ctx, cgraph);
        ggml_cuda_q4_moe_w39_prepare(*cuda_ctx, cgraph);
        ggml_cuda_q38fn_w41_prepare(*cuda_ctx, cgraph); // before w40: shared buffer
        ggml_cuda_q4_moe_w40_prepare(*cuda_ctx, cgraph);
        ggml_cuda_q8_m1_preq_prepare(*cuda_ctx, cgraph);
    }

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
            ggml_cuda_tls_capture_depth++;
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(ggml_cuda_stream_wait_event_capture_safe(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

#if defined(GGML_USE_HIP)
    if (GGML_CUDA_CC_IS_CDNA2(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        ggml_cuda_shexp9_order(cgraph, params);
    }
#endif

    // C25-TAILFUSE3 (GGML_CUDA_AK_TF3_NORM_Q8MF=1): plan [ADD+]RMS_NORM+MUL -> q8mf_pre_i8 scratch reservations
    // before gallocr allocates buffers (runs whether or not HIP graphs / GGML_CUDA_GRAPH_OPT are active).
    cuda_ctx->ak_tf3_producers.clear();
    cuda_ctx->ak_tf3_consumer_act.clear();
    cuda_ctx->ak_tf3_act_ready.clear();
    cuda_ctx->ak_tf3_dst_zeroed.clear();
    cuda_ctx->mmq_scratch_map.clear();
    cuda_ctx->mmq_scratch_ready.clear();

    // C26-MMQ-SCRATCH (#31898 add_scratch): share quantized Q8_1 activations (and ids_dst/expert_bounds for MUL_MAT_ID)
    // across sibling MMQ / MMQ_MMID nodes (e.g. A3B ffn_gate_exps + ffn_up_exps on pp512/pp2048).
    if (params != nullptr && params->add_scratch != nullptr && ggml_cuda_mmq_scratch_enabled()) {
        const int    cc    = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const size_t smpbo = ggml_cuda_info().devices[cuda_ctx->device].smpbo;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * n0 = cgraph->nodes[i];
            if (n0 == nullptr || cuda_ctx->mmq_scratch_map.count(n0) > 0) {
                continue;
            }
            const bool is_mmid = (n0->op == GGML_OP_MUL_MAT_ID);
            if (!is_mmid && n0->op != GGML_OP_MUL_MAT) {
                continue;
            }
            const ggml_tensor * src0 = n0->src[0];
            const ggml_tensor * src1 = n0->src[1];
            const ggml_tensor * ids  = is_mmid ? n0->src[2] : nullptr;
            if (!src0 || !src1 || (is_mmid && !ids) || src1->op == GGML_OP_GLU ||
                src1->type != GGML_TYPE_F32 || n0->type != GGML_TYPE_F32 || !ggml_is_quantized(src0->type)) {
                continue;
            }
            if (is_mmid) {
                if (n0->ne[2] <= MMVQ_MAX_BATCH_SIZE ||
                    (n0->ne[2] <= MMVQ_MOE_SPLIT16_MAX_BATCH && ggml_cuda_mmvq_moe_split16_enabled()) ||
                    !ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], src0->ne[2])) {
                    continue;
                }
            } else {
                if (src1->ne[1] <= 32 || !ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[1], 0)) {
                    continue;
                }
            }

            std::vector<ggml_tensor *> sibs;
            sibs.push_back(n0);
            const bool fb0 = ggml_cuda_mmq_needs_fallback(src0->ne[1]);
            const int scan_end = std::min(cgraph->n_nodes, i + 24);
            for (int j = i + 1; j < scan_end; ++j) {
                ggml_tensor * nj = cgraph->nodes[j];
                if (nj == nullptr) {
                    continue;
                }
                if (nj == src1 || (ids != nullptr && nj == ids)) {
                    break;
                }
                if (nj->op == n0->op && nj->src[1] == src1 && (!is_mmid || nj->src[2] == ids) &&
                    nj->src[0] != nullptr && nj->src[0]->type == src0->type &&
                    nj->src[0]->ne[0] == src0->ne[0] && nj->src[0]->ne[2] == src0->ne[2] &&
                    nj->type == GGML_TYPE_F32 &&
                    ggml_cuda_mmq_needs_fallback(nj->src[0]->ne[1]) == fb0 &&
                    cuda_ctx->mmq_scratch_map.count(nj) == 0) {
                    sibs.push_back(nj);
                }
            }
            if (sibs.size() >= 2) {
                ggml_backend_cuda_context::mmq_scratch_plan plan;
                plan.is_mmid = is_mmid;
                if (ggml_cuda_mmq_compute_scratch_layout(cc, smpbo, src0, src1, ids, n0,
                        plan.off_ids_dst, plan.off_exp_bounds, plan.off_q8_1, plan.total_bytes, plan.J_best)) {
                    plan.scratch = params->add_scratch(params->user_data, plan.total_bytes, sibs.front(), sibs.back());
                    for (ggml_tensor * s : sibs) {
                        cuda_ctx->mmq_scratch_map[s] = plan;
                    }
                }
            }
        }
    }

    // DFLASH2-DRAFT-FLOOR-FUSE / DF2 selector: keep the fused kernels' external inputs live until their dst is written
    if (params != nullptr) {
        ggml_cuda_ak_df2_graph_optimize(cgraph, params->add_alloc_dep, params->user_data);
    }

    // #25952: keep MoE weighted reduction inputs live until the fused dst is written via add_alloc_dep
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (!disable_fusion && params != nullptr && params->add_alloc_dep != nullptr) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL) {
                continue;
            }
            ggml_cuda_moe_weighted_reduction_match match;
            if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                continue;
            }
#if defined(GGML_USE_HIP)
            {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const int s  = i + match.node_count;
                const int total_nodes = match.node_count + 7;
                ggml_cuda_shexp_norm_match snm;
                if (ggml_cuda_moe_shexp_norm_fuse_enabled() && total_nodes <= 31 &&
                    s + 6 < cgraph->n_nodes &&
                    ggml_cuda_match_shexp_norm_fuse(cgraph, s, cc, snm) &&
                    snm.moe_out == match.dst &&
                    match.experts->ne[0] == snm.w->ne[0] &&
                    match.experts->ne[2] * match.experts->ne[3] == snm.x->ne[1]) {
                    std::vector<ggml_op> ops_all(total_nodes);
                    for (int k = 0; k < total_nodes; ++k) {
                        ops_all[k] = cgraph->nodes[i + k]->op;
                    }
                    const int out_idxs[2] = { s + 4, s + 6 };
                    if (ggml_can_fuse_subgraph(cgraph, i, total_nodes, ops_all.data(), out_idxs, 2)) {
                        for (ggml_tensor * inp : {
                                const_cast<ggml_tensor *>(match.experts),
                                const_cast<ggml_tensor *>(match.weights),
                                snm.w, snm.x, snm.shexp_out, snm.residual, snm.norm_w }) {
                            params->add_alloc_dep(params->user_data, inp, snm.dst_res);
                            params->add_alloc_dep(params->user_data, inp, snm.dst_norm);
                        }
                        if (match.expert_scale != nullptr) {
                            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.expert_scale), snm.dst_res);
                            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.expert_scale), snm.dst_norm);
                        }
                        params->add_alloc_dep(params->user_data, snm.dst_res, snm.dst_norm);
                        i += total_nodes - 1;
                        continue;
                    }
                }
            }
#endif
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

#if defined(GGML_USE_HIP)
        // WAVE 22B-2 / WAVE 20B: keep shared-expert gate (+ optional residual+RMSNorm+mul) inputs live until fused outputs finish.
        {
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            for (int i = 0; i + 3 < cgraph->n_nodes; ++i) {
                if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
                    continue;
                }
                ggml_cuda_shexp_norm_match snm;
                if (i + 6 < cgraph->n_nodes && ggml_cuda_match_shexp_norm_fuse(cgraph, i, cc, snm)) {
                    for (ggml_tensor * inp : { snm.w, snm.x, snm.shexp_out, snm.moe_out, snm.residual, snm.norm_w }) {
                        params->add_alloc_dep(params->user_data, inp, snm.dst_res);
                        params->add_alloc_dep(params->user_data, inp, snm.dst_norm);
                    }
                    params->add_alloc_dep(params->user_data, snm.dst_res, snm.dst_norm);
                    i += 6;
                    continue;
                }
                ggml_cuda_shexp_gate_match sm;
                if (!ggml_cuda_match_shexp_gate_fuse(cgraph, i, cc, sm)) {
                    continue;
                }
                params->add_alloc_dep(params->user_data, sm.w,         sm.dst);
                params->add_alloc_dep(params->user_data, sm.x,         sm.dst);
                params->add_alloc_dep(params->user_data, sm.shexp_out, sm.dst);
                params->add_alloc_dep(params->user_data, sm.moe_out,   sm.dst);
                i += 3;
            }
        }

        // WAVE 17A: reserve all inputs and outputs across the entire sibling group.
        {
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
                for (int count : {4, 3, 2}) {
                    if (i + count > cgraph->n_nodes) { continue; }
                    ggml_tensor * a = cgraph->nodes[i];
                    ggml_tensor * b = cgraph->nodes[i + 1];
                    ggml_tensor * c = count >= 3 ? cgraph->nodes[i + 2] : nullptr;
                    ggml_tensor * d = count == 4 ? cgraph->nodes[i + 3] : nullptr;
                    if (!ggml_cuda_q8mf_quad_w17a_supported(a, b, c, d, cc)) { continue; }
                    for (int t = 0; t < count; ++t) {
                        ggml_tensor * dst = cgraph->nodes[i + t];
                        for (int j = 0; j < count; ++j) {
                            ggml_tensor * src = cgraph->nodes[i + j];
                            params->add_alloc_dep(params->user_data, src->src[0], dst);
                            params->add_alloc_dep(params->user_data, src->src[1], dst);
                            if (j < t) { params->add_alloc_dep(params->user_data, src, dst); }
                        }
                    }
                    i += count - 1;
                    break;
                }
            }
        }

        // WAVE 16B: keep inputs and every output disjoint for either sibling order.
        {
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
                ggml_tensor * a = cgraph->nodes[i];
                ggml_tensor * b = cgraph->nodes[i + 1];
                ggml_tensor * c = i + 2 < cgraph->n_nodes ? cgraph->nodes[i + 2] : nullptr;
                const bool triple = c && (ggml_cuda_q8mf_triple_w16a_supported(a, b, c, cc, true) ||
                    ggml_cuda_q8mf_triple_w16a_supported(c, a, b, cc, true));
                if (!triple && !ggml_cuda_q8mf_bf16_w16b_supported(a, b, cc)) {
                    continue;
                }
                const int count = triple ? 3 : 2;
                for (int d = 0; d < count; ++d) {
                    ggml_tensor * dst = cgraph->nodes[i + d];
                    for (int t = 0; t < count; ++t) {
                        ggml_tensor * src = cgraph->nodes[i + t];
                        params->add_alloc_dep(params->user_data, src->src[0], dst);
                        params->add_alloc_dep(params->user_data, src->src[1], dst);
                    }
                    for (int t = 0; t < d; ++t) {
                        params->add_alloc_dep(params->user_data, cgraph->nodes[i + t], dst);
                    }
                }
                i += count - 1;
            }
        }

        // WAVE 16A: preserve all three outputs and the shared activation across the fused launch.
        {
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
                ggml_tensor * a = cgraph->nodes[i];
                ggml_tensor * b = cgraph->nodes[i + 1];
                ggml_tensor * c = cgraph->nodes[i + 2];
                if (!ggml_cuda_q8mf_triple_w16a_supported(a, b, c, cc)) {
                    continue;
                }
                for (ggml_tensor * dst : { a, b, c }) {
                    for (ggml_tensor * src : { a->src[0], b->src[0], c->src[0], a->src[1] }) {
                        params->add_alloc_dep(params->user_data, src, dst);
                    }
                }
                params->add_alloc_dep(params->user_data, a, b);
                params->add_alloc_dep(params->user_data, a, c);
                params->add_alloc_dep(params->user_data, b, c);
                i += 2;
            }
        }

        // WAVE 23C: keep twin small-N M==1 MUL_MAT inputs and outputs non-overlapping so q8m1_gemv_pair fires safely.
        {
            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
                ggml_tensor * mm0 = cgraph->nodes[i];
                ggml_tensor * mm1 = cgraph->nodes[i + 1];
                if (mm0->op != GGML_OP_MUL_MAT || mm1->op != GGML_OP_MUL_MAT) {
                    continue;
                }
                const bool is_glu_pair = i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
                    ((cgraph->nodes[i + 2]->src[0] == mm0 && cgraph->nodes[i + 2]->src[1] == mm1) ||
                     (cgraph->nodes[i + 2]->src[0] == mm1 && cgraph->nodes[i + 2]->src[1] == mm0));
                if (is_glu_pair || !ggml_cuda_q8_m1_pair_supported(mm0, mm1, cc) ||
                    ggml_cuda_q8ip_is_packed(mm0->src[0]) || ggml_cuda_q8ip_is_packed(mm1->src[0])) {
                    continue;
                }
                params->add_alloc_dep(params->user_data, mm0->src[1], mm0);
                params->add_alloc_dep(params->user_data, mm0->src[1], mm1);
                params->add_alloc_dep(params->user_data, mm0, mm1);
                ++i;
            }
        }
#endif

        // EVL-02: keep multi-row topk-moe logits live across ids/weights so DSpark verify (n_tokens=2..8)
        // never drops topk-moe fusion due to gallocr overlaying weights/ids onto logits.
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * n0 = cgraph->nodes[i];
            if (n0->op != GGML_OP_UNARY && n0->op != GGML_OP_SOFT_MAX) {
                continue;
            }
            ggml_cuda_topk_moe_args targs;
            if (!ggml_cuda_topk_moe_fusion(cgraph, i, targs) || targs.delayed_softmax) {
                continue;
            }
            ggml_tensor * logits = n0->src[0];
            if (!logits || ggml_nrows(logits) <= 1) {
                continue;
            }
            int span = (targs.sqrt_softplus ? 2 : 1) + (targs.prob_bias ? 5 : 4) +
                       (targs.norm ? 5 : 0) + (targs.scale ? 1 : 0);
            int id_idx = i + (targs.sqrt_softplus ? 2 : 1) + (targs.prob_bias ? 3 : 2);
            int wt_idx = i + span - 1;
            if (wt_idx < cgraph->n_nodes) {
                params->add_alloc_dep(params->user_data, logits, cgraph->nodes[id_idx]);
                params->add_alloc_dep(params->user_data, logits, cgraph->nodes[wt_idx]);
                i += span - 1;
            }
        }

        // C26-GDN-SUBLAYER + #27301 add_alloc_dep: keep all dynamic sub-layer inputs (conv_st, qkv_t, alpha,
        // beta, state_in, z_in) live until the fused anchor finishes so gallocr never reuses them prematurely.
        if (ggml_cuda_gdn_sublayer_enabled()) {
            ggml_lever_record_fire(GGML_LEVER_G1_GDN_SUBLAYER, 0);
            ggml_cuda_gdn_sublayer_plan opt_sl_plan;
            ggml_cuda_gdn_sublayer_build_plan(cgraph, opt_sl_plan, /*check_addresses=*/false);
            for (const auto & kv : opt_sl_plan.anchors) {
                for (ggml_tensor * root : kv.second.keep_live) {
                    params->add_alloc_dep(params->user_data, root, kv.second.dst);
                }
            }
        }

        // EVL-02 INK2-FUSE + #27301 add_alloc_dep: keep all gallocr-managed fused Inkling-2 anchor inputs
        // (including GGML_OP_NONE split-input copies like ROCm0#s_copy_main#0, distances, kq_mask, k_idxs),
        // gate_bufs, and non-view extra_writes live until the fused anchor finishes so gallocr never overlays them.
        if (ggml_cuda_ink2_fuse_enabled()) {
            ggml_cuda_ink2_plan opt_ink2_plan;
            ggml_cuda_ink2_fuse_plan(cgraph, opt_ink2_plan, /*check_addresses=*/false);
            for (const auto & kv : opt_ink2_plan.anchors) {
                for (ggml_tensor * root : kv.second.keep_live) {
                    if (root != nullptr && root->buffer == nullptr && root->data == nullptr &&
                        (root->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0) {
                        params->add_alloc_dep(params->user_data, root, kv.second.dst);
                    }
                }
                for (const ggml_tensor * ew : kv.second.extra_writes) {
                    if (ew != nullptr && ew->view_src == nullptr && ew->buffer == nullptr && ew->data == nullptr &&
                        (ew->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(ew), kv.second.dst);
                    }
                }
            }
        }
        // S1-Q4-FUSE Track A + Track C + #27301 add_alloc_dep: keep fused hc inputs / reused scratch and PLE/QSA tail
        // inputs live until their anchor runs, so the lifetime guards keep the fusions instead of dropping them
        ggml_cuda_q4hc_add_alloc_deps(cgraph, params->add_alloc_dep, params->user_data);
        ggml_cuda_q4_tail_fuse_add_alloc_deps(cgraph, params->add_alloc_dep, params->user_data);
    }

    // AK-RF-27B-TAIL-FUSE-2 G2 + #27301 add_alloc_dep: keep GLU(SWIGLU, a, b) inputs live until the fused
    // MUL_MAT(w, glu) finishes so gallocr never aliases mm->data onto a or b (q8mf_pre_i8 zeros mm while reading a, b).
    if (params != nullptr && params->add_alloc_dep != nullptr && ggml_cuda_ak_tf2_enabled(2) && ggml_cuda_q8ip_any()) {
        for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
            ggml_tensor * node = cgraph->nodes[i];
            ggml_tensor * next = cgraph->nodes[i + 1];
            if (node->op == GGML_OP_GLU && next->op == GGML_OP_MUL_MAT &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 1 }) &&
                ggml_cuda_q8_mf6_glu_supported(node, next)) {
                params->add_alloc_dep(params->user_data, node->src[0], next);
                if (node->src[1] != node->src[0]) {
                    params->add_alloc_dep(params->user_data, node->src[1], next);
                }
                ++i;
            }
        }
    }

#if defined(GGML_USE_HIP)
    if (params && params->add_alloc_dep) {
        for (int i = 0; i + 3 < cgraph->n_nodes; ++i) {
            if (!ggml_can_fuse_subgraph(cgraph, i,
                    { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 2, i + 3 })) { continue; }
            auto * glu = cgraph->nodes[i + 2];
            auto * down = cgraph->nodes[i + 3];
            if (ggml_cuda_shexp_w39_supported(glu->src[1], glu->src[0], glu, down,
                    ggml_cuda_info().devices[cuda_ctx->device].cc)) {
                params->add_alloc_dep(params->user_data, glu->src[1]->src[1], down);
            }
        }
    }
#endif

    // WAVE 12B (GGML_HIP_Q8_MF6_GLU_M1=1): keep src1 alive through glu so gallocr never aliases glu onto src1
    // when fusing { MUL_MAT(gate), MUL_MAT(up), GLU(SWIGLU) } into q8mf6_direct_m1_glu.
    if (params != nullptr && params->add_alloc_dep != nullptr && ggml_cuda_q8ip_any()) {
        for (int i = 0; i + 2 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, { i + 2 })) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool order_ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                if (order_ok && ggml_cuda_q8_mf6_gate_up_glu_supported(up, gate, glu)) {
                    params->add_alloc_dep(params->user_data, up->src[1], glu);
                    i += 2;
                }
            }
        }
    }

    if (params != nullptr && params->add_scratch != nullptr &&
        ggml_cuda_ak_tf3_norm_q8mf_enabled() && ggml_cuda_q8ip_any()) {
        constexpr size_t Q8MF_A1_L = 8 * 512 + 8 * 64; // 4608 B per 256-k stage
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_tensor * node    = cgraph->nodes[i];
            ggml_tensor * rms_n   = nullptr;
            ggml_tensor * mul_n   = nullptr;
            bool          has_add = false;
            int           end_idx = -1;

            if (node->op == GGML_OP_ADD && ggml_cuda_ak_add_rms_norm_enabled() && i + 2 < cgraph->n_nodes &&
                ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, { i, i + 2 })) {
                rms_n   = cgraph->nodes[i + 1];
                mul_n   = cgraph->nodes[i + 2];
                has_add = true;
                end_idx = i + 2;
            } else if (node->op == GGML_OP_RMS_NORM && i + 1 < cgraph->n_nodes &&
                       ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
                rms_n   = node;
                mul_n   = cgraph->nodes[i + 1];
                has_add = false;
                end_idx = i + 1;
            } else {
                continue;
            }

            if (rms_n->src[0] != (has_add ? node : rms_n->src[0])) {
                continue;
            }
            const ggml_tensor * w = mul_n->src[0] == rms_n ? mul_n->src[1] : (mul_n->src[1] == rms_n ? mul_n->src[0] : nullptr);
            if (w == nullptr || w == rms_n) {
                continue;
            }
            const ggml_tensor * a = has_add ? node->src[0] : rms_n->src[0];
            const ggml_tensor * b = has_add ? node->src[1] : nullptr;
            if (a->type != GGML_TYPE_F32 || !ggml_is_contiguous(a) ||
                (has_add && (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || !ggml_are_same_shape(a, b) ||
                             node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) || !ggml_are_same_shape(a, node))) ||
                rms_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms_n) || !ggml_are_same_shape(a, rms_n) ||
                mul_n->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_n) || !ggml_are_same_shape(a, mul_n) ||
                w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != mul_n->ne[0] || ggml_nrows(w) != 1) {
                continue;
            }
            const int64_t ncols = mul_n->ne[0];
            const int64_t nrows = ggml_nrows(mul_n);
            if (ncols < 1024 || ncols == 1536 || ncols % 256 != 0 || ncols > INT32_MAX ||
                nrows < 1 || nrows > 16 || mul_n->ne[2] != 1 || mul_n->ne[3] != 1) {
                continue;
            }
            float eps = 0.0f;
            memcpy(&eps, rms_n->op_params, sizeof(float));
            if (!(eps >= 0.0f)) {
                continue;
            }

            std::vector<ggml_tensor *> consumers;
            std::vector<int>           consumer_idx;
            const int scan_end = std::min(cgraph->n_nodes, end_idx + 24);
            for (int j = end_idx + 1; j < scan_end; ++j) {
                ggml_tensor * n = cgraph->nodes[j];
                if (n->op == GGML_OP_MUL_MAT && n->src[1] == mul_n && n->type == GGML_TYPE_F32 &&
                    n->src[0] != nullptr && n->src[0]->type == GGML_TYPE_Q8_0 &&
                    n->src[0]->ne[0] == ncols && n->src[0]->ne[1] % 64 == 0 &&
                    n->nb[0] == sizeof(float) && n->nb[1] % sizeof(float) == 0 &&
                    (ggml_cuda_q8ip_is_stage(n->src[0]) || ggml_nbytes(n->src[0]) > (6ULL << 20))) {
                    consumers.push_back(n);
                    consumer_idx.push_back(j);
                }
            }
            if (!consumers.empty()) {
                const size_t abytes = (size_t) (ncols / 256) * Q8MF_A1_L;
                ggml_tensor * act_scratch = params->add_scratch(params->user_data, abytes, node, consumers.back());
                ggml_backend_cuda_context::ak_tf3_norm_plan plan;
                plan.act_scratch  = act_scratch;
                plan.mul_out      = mul_n;
                plan.prod_end     = end_idx;
                plan.has_add      = has_add;
                plan.consumers    = consumers;
                plan.consumer_idx = consumer_idx;
                cuda_ctx->ak_tf3_producers[node] = std::move(plan);
                for (ggml_tensor * c : consumers) {
                    cuda_ctx->ak_tf3_consumer_act[c] = act_scratch;
                }
                i = end_idx; // skip interior fused nodes
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph || ggml_backend_cuda_get_device_count() != 1) {
        return;
    }

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (physical device " + std::to_string(info.devices[device].physical_device) +
                       ", virtual device " + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_info().devices[ctx->device].type;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

#ifdef GGML_USE_HIP
    // mapped host memory is read over PCIe: allow it only as the table of GET_ROWS
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = op->src[i];
        if (!src) {
            continue;
        }
        const ggml_backend_buffer_t buf = src->view_src ? src->view_src->buffer : src->buffer;
        if (buf && ggml_backend_buft_is_cuda_mapped_host(buf->buft) && !(op->op == GGML_OP_GET_ROWS && i == 0)) {
            return false;
        }
    }
#endif

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        if (ggml_is_contiguous(op->src[0])) {
                            return true;
                        }
                        static const bool unary_strided = []() {
                            const char * e = std::getenv("GGML_HIP_UNARY_STRIDED");
                            return e == nullptr || std::atoi(e) != 0;
                        }();
                        return unary_strided && op->src[0]->type == GGML_TYPE_F32 &&
                            op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]) &&
                            ggml_is_contiguous(op);
                    }
                case GGML_UNARY_OP_XIELU:
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (ggml_type_is_exl3(a->type)) {
                    return ggml_cuda_exl3_supports(op, dev_ctx->device);
                }
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                if (a->type == GGML_TYPE_TQ1_0) {
                    return op->op == GGML_OP_MUL_MAT && ggml_is_contiguous(a);
                }
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                static const char k_q4k_get_rows_marker[] __attribute__((used)) =
                    "ggml-cuda: Q8-SERVED-IDLE-1-Q4K-GET-ROWS GPU GET_ROWS for Q4_K/Q5_K/Q6_K (GGML_HIP_GET_ROWS_Q4K, default 1)";
                static const bool get_rows_q4k_on = []() {
                    const char * e = std::getenv("GGML_HIP_GET_ROWS_Q4K");
                    const bool on = ggml_get_rows_kquant_detail::parse_hip_get_rows_q4k_env(e);
                    if (!on) {
                        GGML_LOG_INFO("%s: GGML_HIP_GET_ROWS_Q4K=0 -> GPU Q4_K/Q5_K/Q6_K GET_ROWS disabled (%s)\n",
                            __func__, k_q4k_get_rows_marker);
                    }
                    return on;
                }();
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_IQ4_NL:
                        return true;
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                        return get_rows_q4k_on && (op->src[0]->ne[0] % QK_K == 0);
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I32 && src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % 16 == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // [AK-DTREE-2] tree variant (parent links in src[2]): ssm_conv_tree_f32
            if (op->src[2] != nullptr && (op->src[2]->type != GGML_TYPE_I32 || op->src[1]->ne[0] > 15)) {
                return false;
            }
            // [DTREE-ROUND-OVERHEAD-2] fused tree layout
            if (ggml_get_op_params_i32(op, 0) == 1 && (op->src[1]->ne[0] < 3 || op->src[1]->ne[0] > 5 || op->src[1]->ne[1] % 128 != 0)) {
                return false;
            }
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return true;
        case GGML_OP_CONV_2D_DW:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
            // C7: ONE wide-row TOP_K on HIP -- the AK-ASM-H12 radix select (top-k.cu, GGML_CUDA_TOPK_RADIX=0 disables);
            // the AK-ASM-H13c global-memory bitonic was dropped at the C7 merge (falls through to the ARGSORT rule)
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            // AK-ASM-H12: wide TOP_K rows use the radix select (top-k.cu)
            return op->src[0]->ne[0] <= 1024 ||
                (op->op == GGML_OP_TOP_K && ggml_cuda_top_k_radix_enabled() && ggml_is_contiguous(op->src[0]));
#else
            return true;
#endif
        case GGML_OP_MEAN_D1:
            // AK-ASM-H13b: C6 had no device MEAN_D1 (every qwen4exp hc mix split to the CPU); GGML_CUDA_MEAN_D1=0 restores that
            return ggml_cuda_mean_d1_enabled() && op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            // [Q38FN-GDN-SNAP] snapshots written into an external view: CPU kernel only
            if (ggml_get_op_params_i32(op, 3) != 0) {
                return false;
            }
            // [RS-REPLAY] replay (op param 1 = n_pend > 0): recurrent-kernel replay loop, K == 1, F32 logs
            if (ggml_get_op_params_i32(op, 1) > 0) {
                return ggml_get_op_params_i32(op, 0) == 1 && op->src[6]->type == GGML_TYPE_F32 &&
                    op->src[7]->type == GGML_TYPE_F32 && op->src[8]->type == GGML_TYPE_F32 && op->src[9]->type == GGML_TYPE_I32;
            }
            // [AK-DTREE-2] tree-walk variant (parent links in src[6]): recurrent kernel, F32 state only
            if (op->src[6] != nullptr && (op->src[5]->type != GGML_TYPE_F32 || op->src[6]->type != GGML_TYPE_I32)) {
                return false;
            }
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            return true;
#endif // GGML_USE_MUSA
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
#ifdef GGML_USE_HIP
    // portable allocation, readable by every ROCm device; ops are restricted in supports_op
    if (ggml_backend_buft_is_cuda_mapped_host(buft)) {
        return true;
    }
#endif
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #if defined(GGML_CUDA_USE_GRAPHS) || defined(GGML_HIP_GRAPHS)
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_ALL_QUANTS
        features.push_back({ "FA_ALL_QUANTS", "1" });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    // LLAMA_PLE_PINNED: lets libllama find the buft without linking this backend
    if (strcmp(name, "ggml_backend_cuda_mapped_host_buffer_type") == 0) {
        return (void *)ggml_backend_cuda_mapped_host_buffer_type;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    // UP-FAROWS-HIP C13: FA row-list side channel (ggml_backend_fa_rows_set_t)
    if (strcmp(name, "ggml_backend_fa_rows_set") == 0) {
        return (void *)ggml_cuda_fa_rows_set;
    }
    // LLAMA_DEVICE_SAMPLED_ACCEPT: ggml_backend_spec_sample_accept_t
    if (strcmp(name, "ggml_backend_cuda_spec_sample_accept") == 0) {
        return (void *)ggml_cuda_spec_sample_accept;
    }
    // HSF-5.P host KV mirror (experimental); only looked up when the mirror is enabled
    if (strcmp(name, "ggml_backend_kv_mirror_get_ops") == 0) {
        return (void *)ggml_backend_cuda_kv_mirror_get_ops;
    }
#ifdef GGML_CUDA_FA_ASM_GFX90A_AVAILABLE
    // AK-ASM-H5-PORT test witnesses (NULL = the build has no gfx90a FA asm fast path)
    if (strcmp(name, "ggml_backend_cuda_fa_asm_n_calls") == 0) {
        return (void *)ggml_cuda_fattn_asm_gfx90a_n_calls;
    }
    if (strcmp(name, "ggml_backend_cuda_fa_asm_min_batch") == 0) {
        return (void *)ggml_cuda_fattn_asm_gfx90a_min_batch;
    }
    if (strcmp(name, "ggml_backend_cuda_fa_asm_usable") == 0) {
        return (void *)ggml_cuda_fattn_asm_gfx90a_usable;
    }
    // AK-CK-HD256 (the hd256 CK path; always exported with the asm path, usable() is false when not compiled in)
    if (strcmp(name, "ggml_backend_cuda_fa_ck_hd256_usable") == 0) {
        return (void *)ggml_cuda_fattn_ck_hd256_usable;
    }
    if (strcmp(name, "ggml_backend_cuda_fa_ck_hd256_n_calls") == 0) {
        return (void *)ggml_cuda_fattn_ck_hd256_n_calls;
    }
    if (strcmp(name, "ggml_backend_cuda_fa_asm_n_captured") == 0) {
        return (void *)ggml_cuda_fattn_asm_gfx90a_n_captured;
    }
#endif
    // C8-6-GDN-CHUNKED test witnesses: chunked GDN prefill launches, threshold, device eligibility
    if (strcmp(name, "ggml_backend_cuda_gdn_chunked_n_calls") == 0) {
        return (void *)ggml_cuda_gdn_chunked_n_calls;
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_chunked_min_tokens") == 0) {
        return (void *)ggml_cuda_gdn_chunked_min_tokens;
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_chunked_usable") == 0) {
        return (void *)ggml_cuda_gdn_chunked_usable;
    }
    // AK-RF-27B-TAIL-FUSE-2 test witness: uint64_t (*)(int group), fused launches of that group since process start
    if (strcmp(name, "ggml_backend_cuda_ak_tf2_n_calls") == 0) {
        return (void *)ggml_cuda_ak_tf2_n_calls;
    }
    // AK-C22-SMALLOP-FUSE-2 C2A test witness: flat non-contiguous concat launches since process start
    if (strcmp(name, "ggml_backend_cuda_ak_concat_flat_n_calls") == 0) {
        return (void *)ggml_cuda_ak_concat_flat_n_calls;
    }
    // AK-C22-SMALLOP-FUSE F1 test witness: batched cpy launches since process start
    if (strcmp(name, "ggml_backend_cuda_ak_cpy_batch_n_calls") == 0) {
        return (void *)ggml_cuda_ak_cpy_batch_n_calls;
    }
    // AK-RF-27B-TAIL-FUSE G1 test witness: fused add+rms_norm+mul launches since process start
    if (strcmp(name, "ggml_backend_cuda_ak_add_rms_norm_n_calls") == 0) {
        return (void *)ggml_cuda_ak_add_rms_norm_n_calls;
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_rows_n_calls") == 0) {
        return (void *)ggml_cuda_gdn_rows_n_calls;
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_fused_n_calls") == 0) {
        return (void *)ggml_cuda_gdn_fused_n_calls;
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_fused_auto_cols") == 0) {
        return (void *)gdn_fused_auto_cols;
    }
    // C26-GDN-SUBLAYER test witness: fused 10-op GDN decode/verify sub-layer launches since process start
    if (strcmp(name, "ggml_backend_cuda_gdn_sublayer_n_calls") == 0) {
        return (void *)ggml_cuda_gdn_sublayer_n_calls;
    }
    // INK2-GDN-FUSION-AUDIT test witness: void fn(uint64_t out[GGML_CUDA_SSM_CONV_STAT_COUNT]) (counts need
    // GGML_HIP_SSM_CONV_FUSION_STATS=1): hit_silu, hit_add_silu, hit_inplace, alias_reject, miss, vec4, scalar
    if (strcmp(name, "ggml_backend_cuda_ssm_conv_fusion_stats") == 0) {
        return (void *)ggml_cuda_ssm_conv_fusion_stats;
    }
    // EVL-02 INK2-FUSE test witness: fused Inkling-2 micro-kernel launches since process start
    if (strcmp(name, "ggml_backend_cuda_ink2_fuse_n_calls") == 0) {
        return (void *)ggml_cuda_ink2_fuse_n_calls;
    }
    // AK-ASM-H13b test witness: hc fused-kernel launches since process start
    if (strcmp(name, "ggml_backend_cuda_hc_fuse_n_calls") == 0) {
        return (void *)ggml_cuda_hc_fuse_n_calls;
    }
    // S1-Q4-FUSE Track A / Track C witnesses
    if (strcmp(name, "ggml_backend_cuda_q4hc_n_calls") == 0) {
        return (void *)ggml_cuda_q4hc_n_calls;
    }
    if (strcmp(name, "ggml_backend_cuda_q4_tail_fuse_n_calls") == 0) {
        return (void *)ggml_cuda_q4_tail_fuse_n_calls;
    }
#ifdef GGML_CUDA_TOPK_ASM_GFX90A_AVAILABLE
    // AK-ASM-H11 test witness (NULL = the build has no gfx90a topksoftmax asm fast path)
    if (strcmp(name, "ggml_backend_cuda_topk_asm_n_calls") == 0) {
        return (void *)ggml_cuda_topk_moe_asm_gfx90a_n_calls;
    }
#endif
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
