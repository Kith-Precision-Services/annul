// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <sys/socket.h>

namespace kps::serve {
// Observe irreversible socket failure without reading bytes or mistaking a
// legal write-half-close for abandonment. The scope expires before fd reuse.
class PeerResetWatch {
    struct State {
        explicit State(int descriptor) : fd(descriptor) {}
        std::mutex mutex;
        int fd;
        bool failed{false};
        std::chrono::steady_clock::time_point next{};
        bool cancelled() {
            std::lock_guard<std::mutex> lock(mutex);
            if (failed || fd < 0) return true;
            const auto now = std::chrono::steady_clock::now();
            if (now < next) return false;
            next = now + std::chrono::milliseconds(50);
            int error = 0;
            socklen_t size = sizeof(error);
            failed = ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &size) != 0 || error != 0;
            // EOF alone is deliberately not cancellation: the peer may still read.
            return failed;
        }
        void expire() {
            std::lock_guard<std::mutex> lock(mutex);
            fd = -1;
            failed = true;
        }
    };
    std::shared_ptr<State> state_;
public:
    explicit PeerResetWatch(int descriptor) : state_(std::make_shared<State>(descriptor)) {}
    PeerResetWatch(const PeerResetWatch &) = delete;
    PeerResetWatch & operator=(const PeerResetWatch &) = delete;
    ~PeerResetWatch() { state_->expire(); }
    std::function<bool()> probe() const {
        return [state = state_] { return state->cancelled(); };
    }
};
} // namespace kps::serve
