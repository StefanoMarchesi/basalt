// include/basalt/core/checkpoint_transfer.hpp - a conversation checkpoint's running state between the device and the host.
//
// Every model's checkpoint is the same job: a set of device regions copied into host bytes when it is taken and back
// when a request resumes from it.  The host bytes come from the pooled, page-locked blocks of CheckpointBytes
// (conversation_cache.hpp), so the copies run at link speed and need no staging by the driver.  copy_out and copy_in
// issue one async copy per region of a model's state (a ring and a compressor per layer) and synchronize once; a
// deferred save gathers the regions into one device buffer and copies each segment to the host from there.
// With --checkpoint-pool-vram the pooled blocks are device memory instead: the copies then run device-to-device and
// the running state's head moves by a small device copy (checkpoint_head_in / checkpoint_head_out).
//
//   copy_out / copy_in   the state lands (or is back) when the call returns;
//   CheckpointDeferral   the state is snapshotted on the device at once, in the order of the stream's own work, and
//                        reaches the host while the caller goes on; its bytes are valid after finish().
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace basalt::core {

/// Page-locks pooled checkpoint blocks: pass it to `CheckpointBytes::allocator_type::reserve`.  A lock is refused (the
/// block stays ordinary memory) when the driver's registration allowance cannot take it.
extern const HostPin kCheckpointPin;

/// Whether the host range is page-locked.
bool host_range_pinned(const void* p);
/// Whether the range is device memory (a --checkpoint-pool-vram checkpoint block): the copies between it and the
/// device then run device-to-device, and its head is read with a small device copy.
bool host_range_on_device(const void* p);

/// Reserves the checkpoint pool in device memory (--checkpoint-pool-vram): `count` blocks of `bytes`, cudaMalloc'd on
/// the current device and handed to CheckpointBytes' allocator as reserved blocks.  False when a block cannot be
/// allocated (the ones taken are freed then, none is kept).
bool checkpoint_pool_reserve_vram(size_t bytes, size_t count, std::string& error);

/// A running state's head into a checkpoint's bytes, and back out: a memcpy when the bytes are host memory, a small
/// device copy when they are a --checkpoint-pool-vram block.  `head_out` writes into `dst` (at least `bytes`).
bool checkpoint_head_in(CheckpointBytes& to, const void* head, size_t bytes, std::string& error);
bool checkpoint_head_out(const CheckpointBytes& from, void* dst, size_t bytes, std::string& error);

/// Adopts a checkpoint into another: its tokens, images, source and LRU stamp by copy, its running-state bytes with
/// a device-aware copy - a --checkpoint-pool-vram block's bytes move by a device copy, a host block's by the memcpy
/// the vector copy did.  The serve path adopts a slot's or a parked conversation's checkpoints into a request's
/// chain; a CPU copy of a device block's bytes is the crash this must not have.  False when a copy fails.
bool checkpoint_adopt(ConversationCheckpoint& dst, const ConversationCheckpoint& src, std::string& error);
/// The same for a whole chain: `dst` replaces its contents with adopted copies of `src`'s checkpoints, in order;
/// false at the first failure, keeping what it adopted.
bool checkpoint_adopt_chain(std::vector<ConversationCheckpoint>& dst, const std::vector<ConversationCheckpoint>& src,
                            std::string& error);

/// The regions of every segment into its host bytes; returns when they have landed.  The regions are read as they are
/// now: the caller has the stream idle of writes to them.
bool checkpoint_copy_out(const std::vector<SaveSegment>& segments, cudaStream_t stream, std::string& error);
/// The host bytes of every segment into its regions, queued on `stream` (the work after it sees them); returns once
/// the host bytes have been read, so they may be freed.
bool checkpoint_copy_in(const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error);

/// A running state's regions (both cards' for a split model) into the bytes after its head at `host`, or back from them, each
/// card's on its own stream: copy_out and copy_in for both.
bool running_copy_out(const RunningState& rs, uint8_t* host, std::string& error);
bool running_copy_in(const RunningState& rs, const uint8_t* host, std::string& error);

/// Saves a checkpoint off the caller's critical path.  save() copies the regions into a spare device buffer at device
/// speed, ordered after the stream's earlier work and before its later work, so decode may change the live state at
/// once; the spare then moves to the host on a side stream while the caller carries on.  Nothing may read, move-from or
/// free the segments' host bytes before finish() has returned true.  One save is in flight at a time: save() finishes the
/// previous one.  Host bytes that are not page-locked (a few KiB of small parts) go through a bounce buffer and are copied
/// on by finish(); a save with more of them than the bounce buffer holds is made at once.  A --checkpoint-pool-vram
/// block is device memory: its copy runs device-to-device and it never bounces.
class CheckpointDeferral {
public:
    static constexpr size_t kBounceBytes = size_t(1) << 20;
    CheckpointDeferral() = default;
    ~CheckpointDeferral();
    CheckpointDeferral(const CheckpointDeferral&) = delete;
    CheckpointDeferral& operator=(const CheckpointDeferral&) = delete;
    /// Allocates the spare buffer on the current device (a larger one replaces it); without one save() copies out at
    /// once.  Regions saved afterwards must lie on this device.
    bool reserve(size_t bytes, std::string& error);
    size_t capacity() const { return cap_; }
    /// `key` names the save in flight (pending()): the address of the checkpoint's bytes.
    bool save(const std::vector<SaveSegment>& segments, cudaStream_t stream, const void* key, std::string& error);
    /// The running state's bytes back into its regions through the spare (the save in flight lands first); without a
    /// spare that holds them, a copy per region. Returns once the host bytes are free.
    bool restore(const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error);
    /// The key of the save still in flight (null: none).
    const void* pending() const { return dst_; }
    /// Waits for the host copy; false if it failed (the saved bytes are then unusable).
    bool finish(std::string& error);

private:
    struct Bounced {
        uint8_t* host;
        const uint8_t* bounce;
        size_t bytes;
    };
    void release();
    uint8_t* spare_ = nullptr;
    uint8_t* bounce_ = nullptr;
    size_t cap_ = 0;
    int device_ = -1;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t snapshot_ = nullptr, landed_ = nullptr;
    std::vector<Bounced> tail_;
    const void* dst_ = nullptr;
};

}  // namespace basalt::core
