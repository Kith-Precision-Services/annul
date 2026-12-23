// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 KPS Authors
#pragma once
#include <cerrno>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <poll.h>
#include <sys/socket.h>

namespace kps::serve {
// Observe peer disconnect (socket error, hangup, or FIN/EOF) without consuming
// unread request bytes. Because TCP sends the same FIN for close() and
// shutdown(SHUT_WR) before any response byte is written, a peer that half-closes
// its write side after a request is also treated as cancelled so abandoned
// non-streaming requests cannot run to max_tokens. The scope expires before fd reuse.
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
            if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &size) != 0 || error != 0) {
                failed = true;
                return true;
            }
            struct pollfd pfd {};
            pfd.fd = fd;
            pfd.events = POLLIN
#ifdef POLLRDHUP
                | POLLRDHUP
#endif
                ;
            int ready = 0;
            do {
                ready = ::poll(&pfd, 1, 0);
            } while (ready < 0 && errno == EINTR);
            if (ready < 0) {
                if (errno == EAGAIN) return false;
                failed = true;
                return true;
            }
            if (ready > 0) {
                constexpr int kGoneMask = POLLERR | POLLHUP | POLLNVAL
#ifdef POLLRDHUP
                    | POLLRDHUP
#endif
                    ;
                if ((static_cast<int>(pfd.revents) & kGoneMask) != 0) {
                    failed = true;
                    return true;
                }
                if ((pfd.revents & POLLIN) != 0) {
                    char byte = 0;
                    ssize_t n = 0;
                    do {
                        n = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
                    } while (n < 0 && errno == EINTR);
                    if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)) {
                        failed = true;
                        return true;
                    }
                }
            }
            return false;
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
