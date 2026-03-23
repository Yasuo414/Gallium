#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef int cudaError_t;
#define cudaSuccess 0
#define cudaErrorMemoryAllocation 2
#define cudaMemAttachGlobal 1

#define cudaMemAdviseSetPreferredLocation 3
#define cudaMemAdviseSetAccessedBy 5
#define cudaCpuDeviceId (-1)

typedef cudaError_t (*cudaMalloc_fn)(void **, size_t);
typedef cudaError_t (*cudaMallocManaged_fn)(void **, size_t, unsigned int);
typedef cudaError_t (*cudaGetLastError_fn)(void);
typedef cudaError_t (*cudaMemGetInfo_fn)(size_t *, size_t *);
typedef cudaError_t (*cudaMemAdvise_fn)(const void *, size_t, int, int);
typedef cudaError_t (*cudaGetDevice_fn)(int *);

typedef unsigned int CUresult;
typedef unsigned long long CUdeviceptr;
#define CUDA_SUCCESS 0
#define CUDA_ERROR_OUT_OF_MEMORY 2
#define CU_MEM_ATTACH_GLOBAL 1

#define CU_MEM_ADVISE_SET_PREFERRED_LOCATION 3
#define CU_MEM_ADVISE_SET_ACCESSED_BY 5
#define CU_DEVICE_CPU ((int)-2)

typedef CUresult (*cuMemAlloc_fn)(CUdeviceptr *, size_t);
typedef CUresult (*cuMemAllocManaged_fn)(CUdeviceptr *, size_t, unsigned int);
typedef CUresult (*cuMemGetInfo_fn)(size_t *, size_t *);
typedef CUresult (*cuMemAdvise_fn)(CUdeviceptr, size_t, int, int);

static cudaMalloc_fn real_cudaMalloc = NULL;
static cudaMallocManaged_fn real_cudaMallocManaged = NULL;
static cudaGetLastError_fn real_cudaGetLastError = NULL;
static cudaMemAdvise_fn real_cudaMemAdvise = NULL;
static cudaGetDevice_fn real_cudaGetDevice = NULL;
static cuMemAlloc_fn real_cuMemAlloc = NULL;
static cuMemAlloc_fn real_cuMemAlloc_v2 = NULL;
static cuMemAllocManaged_fn real_cuMemAllocManaged = NULL;
static cuMemAdvise_fn real_cuMemAdvise_driver = NULL;

static size_t managed_total = 0;
static int verbose = 0;

__attribute__((constructor))
static void on_load(void) {
    verbose = (getenv("GALLIUM_VERBOSE") != NULL);

    real_cudaMalloc = (cudaMalloc_fn) dlsym(RTLD_NEXT, "cudaMalloc");
    real_cudaMallocManaged = (cudaMallocManaged_fn) dlsym(RTLD_NEXT, "cudaMallocManaged");
    real_cudaGetLastError = (cudaGetLastError_fn) dlsym(RTLD_NEXT, "cudaGetLastError");
    real_cudaMemAdvise = (cudaMemAdvise_fn) dlsym(RTLD_NEXT, "cudaMemAdvise");
    real_cudaGetDevice = (cudaGetDevice_fn) dlsym(RTLD_NEXT, "cudaGetDevice");
    real_cuMemAlloc = (cuMemAlloc_fn) dlsym(RTLD_NEXT, "cuMemAlloc");
    real_cuMemAlloc_v2 = (cuMemAlloc_fn) dlsym(RTLD_NEXT, "cuMemAlloc_v2");
    real_cuMemAllocManaged = (cuMemAllocManaged_fn) dlsym(RTLD_NEXT, "cuMemAllocManaged");
    real_cuMemAdvise_driver = (cuMemAdvise_fn) dlsym(RTLD_NEXT, "cuMemAdvise");

    if (verbose)
        fprintf(stderr, "[Gallium] Active - Using system RAM\n");
}

static void clear_CUDA_error(void) {
    if (!real_cudaGetLastError) {
        real_cudaGetLastError = (cudaGetLastError_fn)dlsym(RTLD_NEXT, "cudaGetLastError");
    }

    if (real_cudaGetLastError) {
        real_cudaGetLastError();
    }
}

static int get_current_device(void) {
    if (!real_cudaGetDevice) {
        real_cudaGetDevice = (cudaGetDevice_fn)dlsym(RTLD_NEXT, "cudaGetDevice");
    }

    int device = 0;
    if (real_cudaGetDevice) {
        real_cudaGetDevice(&device);
    }

    return device;
}

static void advise_zero_copy(void *ptr, size_t size) {
    if (!real_cudaMemAdvise) {
        real_cudaMemAdvise = (cudaMemAdvise_fn)dlsym(RTLD_NEXT, "cudaMemAdvise");
    }

    if (!real_cudaMemAdvise) {
        return;
    }

    int device = get_current_device();

    real_cudaMemAdvise(ptr, size, cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
    clear_CUDA_error();

    real_cudaMemAdvise(ptr, size, cudaMemAdviseSetAccessedBy, device);
    clear_CUDA_error();
}

static void log_fallback(const char *API, size_t size) {
    if (verbose) {
        fprintf(stderr,
            "[Gallium] %s: VRAM full -> shared RAM: "
            "%.1f MB (total shared: %.1f MB)\n",
            API,
            (double)size / (1024.0 * 1024.0),
            (double)managed_total / (1024.0 * 1024.0)
            );
    }
}

cudaError_t cudaMalloc(void **device_ptr, size_t size) {
    if (!real_cudaMalloc) {
        real_cudaMalloc = (cudaMalloc_fn)dlsym(RTLD_NEXT, "cudaMalloc");
    }

    if (!real_cudaMalloc) {
        return cudaErrorMemoryAllocation;
    }

    cudaError_t error = real_cudaMalloc(device_ptr, size);
    if (error == cudaSuccess) {
        return cudaSuccess;
    }

    clear_CUDA_error();

    if (!real_cudaMallocManaged) {
        real_cudaMallocManaged = (cudaMallocManaged_fn)dlsym(RTLD_NEXT, "cudaMallocManaged");
    }

    if (real_cudaMallocManaged) {
        error = real_cudaMallocManaged(device_ptr, size, cudaMemAttachGlobal);

        if (error == cudaSuccess) {
            advise_zero_copy(*device_ptr, size);
            managed_total += size;
            log_fallback("cudaMalloc", size);

            return cudaSuccess;
        }

        clear_CUDA_error();
    }

    return error;
}

CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) {
    if (!real_cuMemAlloc) {
        real_cuMemAlloc = (cuMemAlloc_fn)dlsym(RTLD_NEXT, "cuMemAlloc");
    }

    if (!real_cuMemAlloc) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    CUresult error = real_cuMemAlloc(dptr, bytesize);
    if (error == CUDA_SUCCESS) {
        return CUDA_SUCCESS;
    }

    clear_CUDA_error();

    if (!real_cuMemAllocManaged) {
        real_cuMemAllocManaged = (cuMemAllocManaged_fn)dlsym(RTLD_NEXT, "cuMemAllocManaged");
    }

    if (real_cuMemAllocManaged) {
        error = real_cuMemAllocManaged(dptr, bytesize, CU_MEM_ATTACH_GLOBAL);

        if (error == CUDA_SUCCESS) {
            advise_zero_copy((void *)(unsigned long)*dptr, bytesize);
            managed_total += bytesize;
            log_fallback("cuMemAlloc", bytesize);

            return CUDA_SUCCESS;
        }

        clear_CUDA_error();
    }

    return error;
}

CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    if (!real_cuMemAlloc_v2) {
        real_cuMemAlloc_v2 = (cuMemAlloc_fn)dlsym(RTLD_NEXT, "cuMemAlloc_v2");
    }

    if (!real_cuMemAlloc_v2) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    CUresult error = real_cuMemAlloc_v2(dptr, bytesize);
    if (error == CUDA_SUCCESS) {
        return CUDA_SUCCESS;
    }

    clear_CUDA_error();

    if (!real_cuMemAllocManaged) {
        real_cuMemAllocManaged = (cuMemAllocManaged_fn)dlsym(RTLD_NEXT, "cuMemAllocManaged");
    }

    if (real_cuMemAllocManaged) {
        error = real_cuMemAllocManaged(dptr, bytesize, CU_MEM_ATTACH_GLOBAL);

        if (error == CUDA_SUCCESS) {
            advise_zero_copy((void *)(unsigned long)*dptr, bytesize);
            managed_total += bytesize;
            log_fallback("cuMemAlloc_v2", bytesize);

            return CUDA_SUCCESS;
        }

        clear_CUDA_error();
    }

    return error;
}

cudaError_t cudaMemGetInfo(size_t *free, size_t *total) {
    static cudaMemGetInfo_fn real_fn = NULL;

    if (!real_fn) {
        real_fn = (cudaMemGetInfo_fn)dlsym(RTLD_NEXT, "cudaMemGetInfo");
    }

    if (!real_fn) {
        return cudaErrorMemoryAllocation;
    }

    cudaError_t error = real_fn(free, total);
    if (error == cudaSuccess) {
        size_t extra = (size_t)12ULL * 1024 * 1024 * 1024;
        *free  += extra;
        *total += extra;
    }

    return error;
}

CUresult cuMemGetInfo_v2(size_t *free, size_t *total) {
    static cuMemGetInfo_fn real_fn = NULL;

    if (!real_fn) {
        real_fn = (cuMemGetInfo_fn)dlsym(RTLD_NEXT, "cuMemGetInfo_v2");
    }

    if (!real_fn) {
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    CUresult error = real_fn(free, total);
    if (error == CUDA_SUCCESS) {
        size_t extra = (size_t)12ULL * 1024 * 1024 * 1024;
        *free  += extra;
        *total += extra;
    }

    return error;
}
