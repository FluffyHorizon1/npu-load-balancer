// Scheduler / BALANCE tests. Device loads are mocked: nothing here calls OpenVINO.
#include "scheduler.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void check(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        std::cerr << "FAIL " << file << ":" << line << " " << expression << "\n";
        ++g_failures;
    }
}

#define CHECK(cond) check(static_cast<bool>(cond), #cond, __FILE__, __LINE__)

void test_resolve_device() {
    CHECK(npu_lb::resolve_device("auto") == "AUTO:NPU,GPU,CPU");
    CHECK(npu_lb::resolve_device("AUTO") == "AUTO:NPU,GPU,CPU");
    CHECK(npu_lb::resolve_device("Hetero") == "HETERO:GPU,CPU");
    CHECK(npu_lb::resolve_device("multi") == "MULTI:GPU,CPU");
    CHECK(npu_lb::resolve_device("NPU") == "NPU");
    CHECK(npu_lb::resolve_device("gpu") == "gpu");
    CHECK(npu_lb::resolve_device("BALANCE") == "BALANCE");
}

void test_skip_unavailable_devices() {
    std::vector<std::string> probed;
    const std::vector<std::string> loaded = npu_lb::select_available_devices(
        {"NPU", "GPU", "CPU"},
        [&](const std::string& device) {
            probed.push_back(device);
            return device != "NPU";  // mock: NPU fails to load, others succeed
        });
    CHECK(probed.size() == 3u);
    CHECK(probed[0] == "NPU");
    CHECK(probed[1] == "GPU");
    CHECK(probed[2] == "CPU");
    CHECK(loaded.size() == 2u);
    CHECK(loaded[0] == "GPU");
    CHECK(loaded[1] == "CPU");

    const std::vector<std::string> none = npu_lb::select_available_devices(
        {"NPU", "GPU"}, [](const std::string&) { return false; });
    CHECK(none.empty());
}

void test_pick_least_busy() {
    const std::vector<npu_lb::LoadSnapshot> empty;
    CHECK(npu_lb::pick_least_busy(empty) == 0u);

    std::vector<npu_lb::LoadSnapshot> equal;
    equal.push_back(npu_lb::LoadSnapshot{false, 0});
    equal.push_back(npu_lb::LoadSnapshot{false, 0});
    equal.push_back(npu_lb::LoadSnapshot{false, 0});
    CHECK(npu_lb::pick_least_busy(equal) == 0u);

    std::vector<npu_lb::LoadSnapshot> least;
    least.push_back(npu_lb::LoadSnapshot{false, 3});
    least.push_back(npu_lb::LoadSnapshot{false, 1});
    least.push_back(npu_lb::LoadSnapshot{false, 2});
    CHECK(npu_lb::pick_least_busy(least) == 1u);

    std::vector<npu_lb::LoadSnapshot> tie;
    tie.push_back(npu_lb::LoadSnapshot{false, 4});
    tie.push_back(npu_lb::LoadSnapshot{false, 1});
    tie.push_back(npu_lb::LoadSnapshot{false, 1});
    CHECK(npu_lb::pick_least_busy(tie) == 1u);

    std::vector<npu_lb::LoadSnapshot> busy;
    busy.push_back(npu_lb::LoadSnapshot{true, 0});
    busy.push_back(npu_lb::LoadSnapshot{false, 5});
    busy.push_back(npu_lb::LoadSnapshot{false, 1});
    CHECK(npu_lb::pick_least_busy(busy) == 2u);

    std::vector<npu_lb::LoadSnapshot> all_busy;
    all_busy.push_back(npu_lb::LoadSnapshot{true, 0});
    all_busy.push_back(npu_lb::LoadSnapshot{true, 0});
    CHECK(npu_lb::pick_least_busy(all_busy) == 2u);
}

void test_scheduler_policy() {
    bool threw = false;
    try {
        npu_lb::LeastBusyScheduler empty(std::vector<std::string>{});
        (void)empty;
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    // NPU fails to load. Preference order among the rest is GPU then CPU.
    const std::vector<std::string> loaded = npu_lb::select_available_devices(
        {"NPU", "GPU", "CPU"}, [](const std::string& device) { return device != "NPU"; });
    npu_lb::LeastBusyScheduler sched(loaded, std::chrono::milliseconds(1));
    const std::vector<std::string> names = sched.names();
    CHECK(names.size() == 2u);
    CHECK(names[0] == "GPU");
    CHECK(names[1] == "CPU");

    const std::size_t gpu = sched.try_acquire();
    const std::size_t cpu = sched.try_acquire();
    CHECK(gpu == 0u);
    CHECK(sched.name_at(gpu) == "GPU");
    CHECK(cpu == 1u);
    CHECK(sched.try_acquire() == sched.size());  // both busy

    sched.complete(gpu);
    CHECK(sched.done_at(gpu) == 1);
    CHECK(sched.try_acquire() == gpu);  // CPU still busy, GPU is the only idle device
    sched.complete(gpu);
    sched.complete(cpu);
    CHECK(sched.done_counts().at("GPU") == 2);
    CHECK(sched.done_counts().at("CPU") == 1);

    // GPU has done more work, so the next request goes to CPU despite GPU being first.
    CHECK(sched.try_acquire() == cpu);
    sched.abandon(cpu);
    CHECK(sched.done_at(cpu) == 1);  // a failed request is not counted
    CHECK(sched.try_acquire() == cpu);
    sched.complete(cpu);

    // Counts are tied, so preference order wins.
    CHECK(sched.done_at(gpu) == 2);
    CHECK(sched.done_at(cpu) == 2);
    CHECK(sched.try_acquire() == gpu);
    sched.abandon(gpu);
}

void test_acquire_waits_until_idle() {
    npu_lb::LeastBusyScheduler sched(std::vector<std::string>{"NPU"}, std::chrono::milliseconds(1));
    const std::size_t held = sched.try_acquire();
    CHECK(held == 0u);

    std::atomic<int> waits{0};
    std::atomic<bool> finished{false};
    sched.set_on_all_busy([&] { waits.fetch_add(1); });

    std::thread worker([&] {
        const std::size_t index = sched.acquire();
        sched.complete(index);
        finished.store(true);
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (waits.load() == 0) {
        if (std::chrono::steady_clock::now() > deadline) {
            break;
        }
        std::this_thread::yield();
    }
    CHECK(waits.load() >= 1);
    CHECK(!finished.load());
    sched.complete(held);
    worker.join();
    CHECK(finished.load());
    CHECK(sched.done_at(0) == 2);
}

void test_concurrent_requests_do_not_share_a_device() {
    constexpr int k_jobs = 12;
    npu_lb::LeastBusyScheduler sched(std::vector<std::string>{"NPU", "GPU", "CPU"}, std::chrono::milliseconds(1));
    std::atomic<int> in_use[3];
    std::atomic<int> max_in_use[3];
    for (int i = 0; i < 3; ++i) {
        in_use[i].store(0);
        max_in_use[i].store(0);
    }
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(k_jobs));
    for (int job = 0; job < k_jobs; ++job) {
        threads.emplace_back([&] {
            ready.fetch_add(1);
            while (!go.load()) {
                std::this_thread::yield();
            }
            const std::size_t index = sched.acquire();
            const int now = in_use[index].fetch_add(1) + 1;
            int prev = max_in_use[index].load();
            while (now > prev && !max_in_use[index].compare_exchange_weak(prev, now)) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            in_use[index].fetch_sub(1);
            sched.complete(index);
        });
    }
    while (ready.load() < k_jobs) {
        std::this_thread::yield();
    }
    go.store(true);
    for (std::thread& thread : threads) {
        thread.join();
    }

    int total = 0;
    for (std::size_t i = 0; i < sched.size(); ++i) {
        CHECK(max_in_use[i].load() <= 1);
        CHECK(in_use[i].load() == 0);
        total += sched.done_at(i);
    }
    CHECK(total == k_jobs);
}

}  // namespace

int main() {
    test_resolve_device();
    test_skip_unavailable_devices();
    test_pick_least_busy();
    test_scheduler_policy();
    test_acquire_waits_until_idle();
    test_concurrent_requests_do_not_share_a_device();
    if (g_failures != 0) {
        std::cerr << g_failures << " failure(s)\n";
        return EXIT_FAILURE;
    }
    std::cout << "scheduler/BALANCE tests passed\n";
    return EXIT_SUCCESS;
}
