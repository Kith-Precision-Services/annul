// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include "mini_wide_tool_tape.hpp"
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <span>
#include <sys/mman.h>
#include <sys/stat.h>

namespace kps::serve::borrowed::tool_tape {

// One private, supervisor-owned scratch file for this peer pair. Supports 1..8
// independent slots (1 slot = `bytes` for single-owner verify, N slots = N * `bytes`
// for multi-owner Kind::multi_draft without socket-buffer blocking). The receiver
// must finish copying each slot's view before sending the next tape command.
class MappedVerifyRows {
    struct Stamp {
        uint64_t request_id, sequence, count;
    };
public:
    static constexpr std::size_t bytes=sizeof(Stamp)+max_elements*sizeof(float);

    explicit MappedVerifyRows(bool producer,const char* path=std::getenv("ANNUL_WIDE_MAPPED_ROWS"))
        : producer_(producer) {
        if (!path || !*path) return;
        require(path[0]=='/',"mapped verify scratch must be absolute");
        const int fd=open(path,(producer ? O_RDWR : O_RDONLY)|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
        require(fd>=0,"mapped verify scratch open failed");
        struct stat st{};
        const std::size_t sz=fstat(fd,&st)==0 && st.st_size>0 ? static_cast<std::size_t>(st.st_size) : 0u;
        const std::size_t nslots=(sz>=bytes && (sz%bytes)==0) ? (sz/bytes) : 0u;
        const bool private_file=nslots>=1 && nslots<=managed_lane_ceiling &&
                S_ISREG(st.st_mode) && st.st_uid==geteuid() &&
                (st.st_mode&0777)==0600 && st.st_nlink==1;
        void* address=private_file
            ? mmap(nullptr,nslots*bytes,PROT_READ|(producer ? PROT_WRITE : 0),MAP_SHARED,fd,0)
            : MAP_FAILED;
        close(fd);
        require(address!=MAP_FAILED,"mapped verify scratch incompatible");
        base_=static_cast<std::byte*>(address);
        slots_=static_cast<unsigned>(nslots);
    }

    ~MappedVerifyRows() { if (base_) munmap(base_,static_cast<std::size_t>(slots_)*bytes); }
    MappedVerifyRows(const MappedVerifyRows&)=delete;
    MappedVerifyRows& operator=(const MappedVerifyRows&)=delete;
    explicit operator bool() const noexcept { return base_!=nullptr; }
    unsigned slots() const noexcept { return slots_; }

    uint64_t publish(uint64_t request_id,std::span<const float> logits) {
        return publish_slot(0,request_id,logits);
    }

    uint64_t publish_slot(unsigned slot,uint64_t request_id,std::span<const float> logits) {
        require(base_ && producer_ && slot<slots_ && request_id && !logits.empty() &&
                logits.size()<=max_elements,"invalid mapped verify publish");
        std::byte* seg=base_+static_cast<std::size_t>(slot)*bytes;
        const Stamp stamp{request_id,++sequence_[slot],logits.size()};
        std::memcpy(seg+sizeof(Stamp),logits.data(),logits.size_bytes());
        std::memcpy(seg,&stamp,sizeof(stamp));
        std::atomic_thread_fence(std::memory_order_release);
        return stamp.sequence;
    }

    std::span<const float> view(uint64_t request_id,uint64_t sequence,std::size_t count) {
        return view_slot(0,request_id,sequence,count);
    }

    std::span<const float> view_slot(unsigned slot,uint64_t request_id,uint64_t sequence,std::size_t count) {
        require(base_ && !producer_ && slot<slots_ && request_id && sequence==sequence_[slot]+1 &&
                count && count<=max_elements,"invalid mapped verify reference");
        std::atomic_thread_fence(std::memory_order_acquire);
        const std::byte* seg=base_+static_cast<std::size_t>(slot)*bytes;
        Stamp stamp{};
        std::memcpy(&stamp,seg,sizeof(stamp));
        require(stamp.request_id==request_id && stamp.sequence==sequence &&
                stamp.count==count,"mapped verify reference does not own the rows");
        sequence_[slot]=sequence;
        return {reinterpret_cast<const float*>(seg+sizeof(Stamp)),count};
    }
private:
    std::byte* base_{};
    bool producer_;
    unsigned slots_{};
    std::array<uint64_t,managed_lane_ceiling> sequence_{};
};

} // namespace kps::serve::borrowed::tool_tape
