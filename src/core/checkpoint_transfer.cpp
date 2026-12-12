// src/core/checkpoint_transfer.cpp - a conversation checkpoint's running state between the device and the host.
#include "basalt/core/checkpoint_transfer.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/region_copy.hpp"

#include <cstring>
#include <limits>

namespace basalt::core {
namespace {

bool lock_block(void* p, size_t bytes) {
    uint64_t allowance = 0;
    std::string why;
    if (host_pin_budget(allowance, why) && allowance < bytes) return false;
    if (cudaHostRegister(p, bytes, cudaHostRegisterPortable) == cudaSuccess) return true;
    cudaGetLastError();
    return false;
}

void unlock_block(void* p) {
    if (cudaHostUnregister(p) != cudaSuccess) cudaGetLastError();
}

void free_device_block(void* p) {
    if (cudaFree(p) != cudaSuccess) cudaGetLastError();
}

bool fail(std::string& error, const char* what, cudaError_t status) {
    error = std::string("checkpoint transfer ") + what + ": " + cudaGetErrorString(status);
    return false;
}

template <typename Segment>
bool validate_segments(const std::vector<Segment>& segments, std::string& error) {
    for (const Segment& s : segments) {
        size_t seg_bytes = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (!r.dev || !s.host) {
                error = "checkpoint transfer: a running-state region has no buffer";
                return false;
            }
            if (r.bytes > std::numeric_limits<size_t>::max() - seg_bytes) {
                error = "checkpoint transfer: segment byte size overflows";
                return false;
            }
            seg_bytes += r.bytes;
        }
    }
    return true;
}

}  // namespace

const HostPin kCheckpointPin = {lock_block, unlock_block};

bool host_range_pinned(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost;
}

bool host_range_on_device(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeDevice;
}

bool checkpoint_pool_reserve_vram(size_t bytes, size_t count, std::string& error) {
    std::vector<void*> got;
    for (size_t i = 0; i < count; ++i) {
        void* b = nullptr;
        const cudaError_t e = cudaMalloc(&b, bytes);
        if (e != cudaSuccess) {
            for (void* x : got) (void) cudaFree(x);
            error = std::string("checkpoint pool (VRAM) reserve: ") + cudaGetErrorString(e);
            return false;
        }
        got.push_back(b);
    }
    kCheckpointBlockFree = &free_device_block;
    CheckpointBytes::allocator_type::reserve_device(got, bytes);
    return true;
}

bool checkpoint_head_in(CheckpointBytes& to, const void* head, size_t bytes, std::string& error) {
    if (bytes == 0) return true;
    uint8_t* dst = to.data();
    if (dst == nullptr || head == nullptr) {
        error = "checkpoint transfer: a running-state head has no buffer";
        return false;
    }
    if (host_range_on_device(dst)) {
        if (const cudaError_t e = cudaMemcpy(dst, head, bytes, cudaMemcpyHostToDevice); e != cudaSuccess)
            return fail(error, "head copy in", e);
        return true;
    }
    std::memcpy(dst, head, bytes);
    return true;
}

bool checkpoint_head_out(const CheckpointBytes& from, void* dst, size_t bytes, std::string& error) {
    if (bytes == 0) return true;
    const uint8_t* src = from.data();
    if (dst == nullptr || src == nullptr) {
        error = "checkpoint transfer: a running-state head has no buffer";
        return false;
    }
    if (host_range_on_device(src)) {
        if (const cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost); e != cudaSuccess)
            return fail(error, "head copy out", e);
        return true;
    }
    std::memcpy(dst, src, bytes);
    return true;
}

bool checkpoint_adopt(ConversationCheckpoint& dst, const ConversationCheckpoint& src, std::string& error) {
    dst = ConversationCheckpoint{};
    dst.source = src.source;
    dst.ids = src.ids;
    dst.imgs = src.imgs;
    dst.used = src.used;
    // --checkpoint-pool-vram refuses a layer split at startup (cache_size.cpp): stage parts are empty there, and a
    // host-mode copy of them stays the vector's.
    dst.stage_parts = src.stage_parts;
    CheckpointBytes* const to[5] = {&dst.state_a, &dst.state_b, &dst.state_c, &dst.state_d, &dst.state_e};
    const CheckpointBytes* const from[5] = {&src.state_a, &src.state_b, &src.state_c, &src.state_d, &src.state_e};
    for (int k = 0; k < 5; ++k) {
        const size_t n = from[k]->size();
        if (n == 0) continue;
        to[k]->resize(n);   // a pooled block: device in --checkpoint-pool-vram mode
        const bool src_dev = host_range_on_device(from[k]->data());
        const bool dst_dev = host_range_on_device(to[k]->data());
        if (!src_dev && !dst_dev) {
            std::memcpy(to[k]->data(), from[k]->data(), n);   // host mode: as the vector copy did
            continue;
        }
        const cudaMemcpyKind kind = src_dev ? (dst_dev ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost)
                                            : cudaMemcpyHostToDevice;
        if (const cudaError_t e = cudaMemcpy(to[k]->data(), from[k]->data(), n, kind); e != cudaSuccess)
            return fail(error, "checkpoint adopt", e);
    }
    return true;
}
bool checkpoint_adopt_chain(std::vector<ConversationCheckpoint>& dst, const std::vector<ConversationCheckpoint>& src,
                            std::string& error) {
    dst.clear();
    dst.reserve(src.size());
    for (const ConversationCheckpoint& s : src) {
        ConversationCheckpoint c;
        if (!checkpoint_adopt(c, s, error)) return false;
        dst.push_back(std::move(c));
    }
    return true;
}

bool checkpoint_copy_out(const std::vector<SaveSegment>& segments, cudaStream_t stream, std::string& error) {
    if (!validate_segments(segments, error)) return false;
    bool queued = false;
    for (const SaveSegment& s : segments) {
        // the bytes a --checkpoint-pool-vram pool holds are device memory: the copy is device-to-device
        const cudaMemcpyKind kind = host_range_on_device(s.host) ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost;
        size_t at = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (const cudaError_t e = cudaMemcpyAsync(s.host + at, r.dev, r.bytes, kind, stream); e != cudaSuccess) {
                if (queued) (void) cudaStreamSynchronize(stream);
                return fail(error, "copy out", e);
            }
            queued = true;
            at += r.bytes;
        }
    }
    if (const cudaError_t e = cudaStreamSynchronize(stream); e != cudaSuccess) return fail(error, "synchronize", e);
    return true;
}

bool checkpoint_copy_in(const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error) {
    if (!validate_segments(segments, error)) return false;
    bool queued = false;
    for (const RestoreSegment& s : segments) {
        // as copy out: a --checkpoint-pool-vram block is device memory, the copy device-to-device
        const cudaMemcpyKind kind = host_range_on_device(s.host) ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        size_t at = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (const cudaError_t e = cudaMemcpyAsync(r.dev, s.host + at, r.bytes, kind, stream); e != cudaSuccess) {
                if (queued) (void) cudaStreamSynchronize(stream);
                return fail(error, "copy in", e);
            }
            queued = true;
            at += r.bytes;
        }
    }
    // the host bytes are free to move once the last copy has left them
    if (const cudaError_t e = cudaStreamSynchronize(stream); e != cudaSuccess) return fail(error, "synchronize", e);
    return true;
}

bool running_copy_out(const RunningState& rs, uint8_t* host, std::string& error) {
    uint8_t* at = host + rs.head.size();
    if (!checkpoint_copy_out({{at, rs.regions}}, (cudaStream_t) rs.stream, error)) return false;
    size_t skip = rs.regions_bytes();
    if (!rs.peer_regions.empty()) {
        const OnDevice on(rs.peer_device);
        if (!checkpoint_copy_out({{at + skip, rs.peer_regions}}, (cudaStream_t) rs.peer_stream, error)) return false;
    }
    skip += RunningState::sum(rs.peer_regions);
    for (const RunningState::LaterCard& c : rs.further) {
        if (c.regions.empty()) continue;
        const OnDevice on(c.device);
        if (!checkpoint_copy_out({{at + skip, c.regions}}, (cudaStream_t) c.stream, error)) return false;
        skip += RunningState::sum(c.regions);
    }
    return true;
}

bool running_copy_in(const RunningState& rs, const uint8_t* host, std::string& error) {
    const uint8_t* at = host + rs.head.size();
    if (!checkpoint_copy_in({{at, rs.regions}}, (cudaStream_t) rs.stream, error)) return false;
    size_t skip = rs.regions_bytes();
    if (!rs.peer_regions.empty()) {
        const OnDevice on(rs.peer_device);
        if (!checkpoint_copy_in({{at + skip, rs.peer_regions}}, (cudaStream_t) rs.peer_stream, error)) return false;
    }
    skip += RunningState::sum(rs.peer_regions);
    for (const RunningState::LaterCard& c : rs.further) {
        if (c.regions.empty()) continue;
        const OnDevice on(c.device);
        if (!checkpoint_copy_in({{at + skip, c.regions}}, (cudaStream_t) c.stream, error)) return false;
        skip += RunningState::sum(c.regions);
    }
    return true;
}

CheckpointDeferral::~CheckpointDeferral() { release(); }

void CheckpointDeferral::release() {
    const OnDevice on(device_);
    if (stream_) (void) cudaStreamSynchronize(stream_);
    if (landed_) cudaEventDestroy(landed_);
    if (snapshot_) cudaEventDestroy(snapshot_);
    if (stream_) cudaStreamDestroy(stream_);
    if (spare_) cudaFree(spare_);
    if (bounce_) cudaFreeHost(bounce_);
    spare_ = nullptr;
    bounce_ = nullptr;
    stream_ = nullptr;
    snapshot_ = landed_ = nullptr;
    cap_ = 0;
    device_ = -1;
    dst_ = nullptr;
    tail_.clear();
}

bool CheckpointDeferral::reserve(size_t bytes, std::string& error) {
    if (bytes <= cap_ || !bytes) return true;
    if (dst_ && !finish(error)) return false;
    release();
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    device_ = dev;
    cudaError_t e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&snapshot_, cudaEventDisableTiming);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&landed_, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        release();
        (void) cudaGetLastError();   // the caller only warns: this failure must not stay the thread's last error for the next launch check
        error = std::string("cannot create the deferred checkpoint stream: ") + cudaGetErrorString(e);
        return false;
    }
    e = cudaMalloc((void**) &spare_, bytes);
    if (e == cudaSuccess) e = cudaHostAlloc((void**) &bounce_, kBounceBytes, cudaHostAllocPortable);
    if (e != cudaSuccess) {
        release();
        (void) cudaGetLastError();   // the caller only warns: this failure must not stay the thread's last error for the next launch check
        error = std::string("cannot allocate the deferred checkpoint buffer: ") + cudaGetErrorString(e);
        return false;
    }
    cap_ = bytes;
    return true;
}

bool CheckpointDeferral::save(const std::vector<SaveSegment>& segments, cudaStream_t stream, const void* key, std::string& error) {
    if (dst_ && !finish(error)) return false;
    if (!validate_segments(segments, error)) return false;
    size_t total = 0, loose = 0;
    bool overflow = false;
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        if (n > std::numeric_limits<size_t>::max() - total) {
            overflow = true;
            break;
        }
        total += n;
        // a --checkpoint-pool-vram block is device memory: its copy runs device-to-device, it never bounces
        if (n && !host_range_pinned(s.host) && !host_range_on_device(s.host)) loose += n;
    }
    // host bytes the driver would stage itself make the copy wait for the host: more than the bounce buffer holds, and
    // the save is made at once instead
    if (overflow || !spare_ || total > cap_ || !total || loose > kBounceBytes) return checkpoint_copy_out(segments, stream, error);
    const OnDevice on(device_);
    // snapshot: every region into the spare, in the stream's order, so work queued after this call cannot change it (a
    // launch per segment, not a copy per region)
    size_t at = 0;
    bool d2d_queued = false;
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        if (const cudaError_t e = regions_gather(s.regions, spare_ + at, stream); e != cudaSuccess) {
            (void) cudaStreamSynchronize(stream);
            return fail(error, "snapshot", e);
        }
        d2d_queued = true;
        at += n;
    }
    cudaError_t e = cudaEventRecord(snapshot_, stream);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(stream_, snapshot_, 0);
    if (e != cudaSuccess) {
        if (d2d_queued) (void) cudaStreamSynchronize(stream);
        return fail(error, "snapshot order", e);
    }
    // one host copy per segment; a segment on ordinary memory goes through the bounce buffer and is copied on at finish()
    size_t from = 0, bounced = 0;
    tail_.clear();
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        const bool direct = host_range_pinned(s.host) || host_range_on_device(s.host);
        uint8_t* to = direct ? s.host : bounce_ + bounced;
        if (!direct) {
            tail_.push_back({s.host, bounce_ + bounced, n});
            bounced += n;
        }
        if (e = cudaMemcpyAsync(to, spare_ + from, n,
                                host_range_on_device(to) ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost, stream_); e != cudaSuccess) {
            (void) cudaStreamSynchronize(stream_);
            tail_.clear();
            return fail(error, "copy out", e);
        }
        from += n;
    }
    if (e = cudaEventRecord(landed_, stream_); e != cudaSuccess) {
        (void) cudaStreamSynchronize(stream_);
        tail_.clear();
        return fail(error, "copy out", e);
    }
    dst_ = key;
    return true;
}

bool CheckpointDeferral::restore(const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error) {
    if (!finish(error)) return false;
    if (!validate_segments(segments, error)) return false;
    size_t total = 0;
    bool overflow = false;
    for (const RestoreSegment& s : segments) {
        const size_t n = s.bytes();
        if (n > std::numeric_limits<size_t>::max() - total) {
            overflow = true;
            break;
        }
        total += n;
    }
    if (overflow || !spare_ || total > cap_) return checkpoint_copy_in(segments, stream, error);
    const OnDevice on(device_);
    // one host copy a segment into the spare, then one launch spreads it over the regions
    size_t at = 0;
    bool queued = false;
    for (const RestoreSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        // a --checkpoint-pool-vram block is device memory: the copy into the spare is device-to-device
        if (const cudaError_t e = cudaMemcpyAsync(spare_ + at, s.host, n,
                host_range_on_device(s.host) ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, stream); e != cudaSuccess) {
            if (queued) (void) cudaStreamSynchronize(stream);
            return fail(error, "copy in", e);
        }
        queued = true;
        if (const cudaError_t e = regions_scatter(s.regions, spare_ + at, stream); e != cudaSuccess) {
            (void) cudaStreamSynchronize(stream);
            return fail(error, "copy in", e);
        }
        at += n;
    }
    // the host bytes are free to move once the copy has left them
    if (const cudaError_t e = cudaStreamSynchronize(stream); e != cudaSuccess) return fail(error, "synchronize", e);
    return true;
}

bool CheckpointDeferral::finish(std::string& error) {
    if (!dst_) return true;
    const OnDevice on(device_);
    const cudaError_t c = cudaEventSynchronize(landed_);
    if (c == cudaSuccess)
        for (const Bounced& b : tail_) std::memcpy(b.host, b.bounce, b.bytes);
    tail_.clear();
    dst_ = nullptr;
    if (c == cudaSuccess) return true;
    error = std::string("conversation checkpoint deferred copy: ") + cudaGetErrorString(c);
    return false;
}

}  // namespace basalt::core
