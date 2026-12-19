#pragma once

#include "basalt/core/gpu_mem_info.hpp"

namespace basalt::core {

/// Whether kernels can read ordinary host file mappings on this integrated device.
inline bool current_device_pageable_mapping() {
    if (!current_device_integrated()) return false;
    int device = 0, pageable = 0, host_tables = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&host_tables, cudaDevAttrPageableMemoryAccessUsesHostPageTables, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return pageable != 0 && host_tables != 0;
}

}  // namespace basalt::core
