// Least-busy BALANCE scheduler and device-name helpers.
// No OpenVINO and no Win32 calls, so unit tests can run without NPU/GPU hardware.
// Copyright (c) 2026 Secured Cyber Solutions Ltd. See LICENSE.
#pragma once

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace npu_lb {

// AUTO / HETERO / MULTI are case-insensitive. Every other name is returned unchanged
// so "gpu" is not rewritten to "GPU" (OpenVINO device names are matched as given).
inline std::string resolve_device(const std::string& device) {
    std::string upper = device;
    for (char& c : upper) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    if (upper == "AUTO") {
        return "AUTO:NPU,GPU,CPU";
    }
    if (upper == "HETERO") {
        return "HETERO:GPU,CPU";
    }
    if (upper == "MULTI") {
        return "MULTI:GPU,CPU";
    }
    return device;
}

// Keep devices whose probe succeeds, in the original preference order.
// BALANCE uses this to skip devices that fail to load a pipeline.
template <typename Probe>
std::vector<std::string> select_available_devices(const std::vector<std::string>& requested, Probe probe) {
    std::vector<std::string> available;
    available.reserve(requested.size());
    for (const std::string& device : requested) {
        if (probe(device)) {
            available.push_back(device);
        }
    }
    return available;
}

// Idle device with the smallest completed-request count.
// Equal counts keep the earlier device (configuration preference order).
// Returns devices.size() when every device is busy or the list is empty.
struct LoadSnapshot {
    bool busy = false;
    int done = 0;
};

inline std::size_t pick_least_busy(const std::vector<LoadSnapshot>& devices) {
    std::size_t best = devices.size();
    for (std::size_t i = 0; i < devices.size(); ++i) {
        if (devices[i].busy) {
            continue;
        }
        if (best == devices.size() || devices[i].done < devices[best].done) {
            best = i;
        }
    }
    return best;
}

// One slot per loaded device. acquire() blocks until a device is idle, then marks it busy.
// complete() counts a finished request and clears busy. abandon() clears busy without counting
// (the request failed before it could run).
class LeastBusyScheduler {
public:
    explicit LeastBusyScheduler(std::vector<std::string> names,
                                std::chrono::milliseconds idle_wait = std::chrono::milliseconds(50))
        : idle_wait_(idle_wait) {
        if (names.empty()) {
            throw std::invalid_argument("LeastBusyScheduler needs at least one device");
        }
        devs_.reserve(names.size());
        for (std::string& name : names) {
            devs_.push_back(std::make_unique<DeviceState>(std::move(name)));
        }
    }

    LeastBusyScheduler(const LeastBusyScheduler&) = delete;
    LeastBusyScheduler& operator=(const LeastBusyScheduler&) = delete;

    std::size_t size() const { return devs_.size(); }

    const std::string& name_at(std::size_t index) const { return devs_.at(index)->name; }

    int done_at(std::size_t index) const { return devs_.at(index)->done.load(); }

    std::vector<std::string> names() const {
        std::vector<std::string> out;
        out.reserve(devs_.size());
        for (const auto& dev : devs_) {
            out.push_back(dev->name);
        }
        return out;
    }

    std::map<std::string, int> done_counts() const {
        std::map<std::string, int> counts;
        for (const auto& dev : devs_) {
            counts[dev->name] = dev->done.load();
        }
        return counts;
    }

    // Optional hook invoked when a caller has to wait because every device is busy.
    // Used by tests to observe the wait without sleeping on a timer. Not called while the pick lock is held.
    void set_on_all_busy(std::function<void()> hook) { on_all_busy_ = std::move(hook); }

    // Marks the chosen device busy. Returns size() if none are idle.
    std::size_t try_acquire() {
        std::lock_guard<std::mutex> guard(pick_);
        std::vector<LoadSnapshot> snapshot;
        snapshot.reserve(devs_.size());
        for (const auto& dev : devs_) {
            snapshot.push_back(LoadSnapshot{dev->busy.load(), dev->done.load()});
        }
        const std::size_t index = pick_least_busy(snapshot);
        if (index < devs_.size()) {
            devs_[index]->busy.store(true);
        }
        return index;
    }

    std::size_t acquire() {
        for (;;) {
            const std::size_t index = try_acquire();
            if (index < devs_.size()) {
                return index;
            }
            if (on_all_busy_) {
                on_all_busy_();
            }
            std::this_thread::sleep_for(idle_wait_);
        }
    }

    void complete(std::size_t index) {
        DeviceState& dev = *devs_.at(index);
        dev.done.fetch_add(1);
        dev.busy.store(false);
    }

    void abandon(std::size_t index) { devs_.at(index)->busy.store(false); }

private:
    struct DeviceState {
        std::string name;
        std::atomic<bool> busy{false};
        std::atomic<int> done{0};

        explicit DeviceState(std::string device_name) : name(std::move(device_name)) {}

        DeviceState(const DeviceState&) = delete;
        DeviceState& operator=(const DeviceState&) = delete;
        DeviceState(DeviceState&&) = delete;
        DeviceState& operator=(DeviceState&&) = delete;
    };

    std::vector<std::unique_ptr<DeviceState>> devs_;
    std::mutex pick_;
    std::chrono::milliseconds idle_wait_;
    std::function<void()> on_all_busy_;
};

}  // namespace npu_lb
