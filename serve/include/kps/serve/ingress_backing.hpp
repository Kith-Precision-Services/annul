// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <new>
#include <string>
#include <string_view>
#include <utility>

namespace kps::serve {

struct IngressCapacity : std::bad_alloc {};

// One listener owns an allocator budget; payloads retain its lifetime even
// when the socket or listener is gone. Charges are actual allocator requests.
class IngressBacking final : public std::pmr::memory_resource {
public:
    explicit IngressBacking(std::uint64_t limit) : limit_(limit) {}
    std::uint64_t held() const noexcept { return held_.load(std::memory_order_relaxed); }
private:
    void* do_allocate(std::size_t bytes, std::size_t alignment) override {
        auto current = held();
        do {
            if (current > limit_ || bytes > limit_ - current) throw IngressCapacity();
        } while (!held_.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed));
        try {
            return std::pmr::new_delete_resource()->allocate(bytes, alignment);
        } catch (const std::bad_alloc&) {
            held_.fetch_sub(bytes, std::memory_order_relaxed);
            throw IngressCapacity();
        }
    }

    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override {
        std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
        held_.fetch_sub(bytes, std::memory_order_relaxed);
    }

    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }

    const std::uint64_t limit_;
    std::atomic<std::uint64_t> held_{0};
};

struct IngressPayload {
    // The bytes must deallocate before their memory resource is released.
    const std::shared_ptr<IngressBacking> backing;
    std::pmr::string bytes;

    explicit IngressPayload(std::shared_ptr<IngressBacking> source)
        : backing(std::move(source)), bytes(backing.get()) {}
    IngressPayload(const IngressPayload&) = delete;
    IngressPayload& operator=(const IngressPayload&) = delete;
};

} // namespace kps::serve
