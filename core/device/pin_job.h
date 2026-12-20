/* pin_job.h -- a pinned range's lock that runs on a thread while the caller fills the range
 * (rad_dev_alloc_begin, aql.cpp). The lock is a function that says whether it locked everything
 * and, if not, why; join() waits for it and says the same. Nothing is shared with the caller but
 * the range, which the caller writes and the lock only takes. */
#pragma once
#include <functional>
#include <string>
#include <system_error>
#include <thread>

namespace rad {

class PinJob {
public:
    using LockFn = std::function<bool(std::string* why)>;

    PinJob() = default;
    PinJob(const PinJob&)            = delete;
    PinJob& operator=(const PinJob&) = delete;
    ~PinJob() { std::string ignored; (void)join(&ignored); }

    /* Starts `fn` on a thread. False (with `why`) when there is no thread to run it. */
    bool start(LockFn fn, std::string* why) {
        try {
            th_ = std::thread([this, f = std::move(fn)] { ok_ = f(&why_); });
        } catch (const std::system_error& e) {
            *why = std::string("no thread for the lock: ") + e.what();
            return false;
        }
        return true;
    }

    /* Waits for the lock; whether it locked everything. Not started: true. Again: the same. */
    bool join(std::string* why) {
        if (th_.joinable()) th_.join();
        if (!ok_ && why) *why = why_;
        return ok_;
    }

private:
    std::thread th_;
    bool        ok_ = true;
    std::string why_;
};

}  /* namespace rad */
