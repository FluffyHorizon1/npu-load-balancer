// npu-lb: OpenVINO GenAI NPU / GPU / CPU load balancer, benchmarker, chat and Suricata alert triage.
// Copyright (c) 2026 Secured Cyber Solutions Ltd (UK company 15477675). See LICENSE (non-commercial).
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <openvino/genai/llm_pipeline.hpp>
#include <openvino/openvino.hpp>

namespace fs = std::filesystem;
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static const char* VERSION = "0.1.0";

// ----------------------------------------------------------------------------- helpers
static fs::path exe_dir() {
    wchar_t buf[MAX_PATH];
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    return fs::path(buf).parent_path();
}
static std::string lower(std::string s) { for (auto& c : s) c = (char)tolower((unsigned char)c); return s; }
static std::string upper(std::string s) { for (auto& c : s) c = (char)toupper((unsigned char)c); return s; }
static std::vector<std::string> split(const std::string& s, char sep = ',') {
    std::vector<std::string> out; std::stringstream ss(s); std::string t;
    while (std::getline(ss, t, sep)) if (!t.empty()) out.push_back(t);
    return out;
}
static double peak_ws_gb() {
    PROCESS_MEMORY_COUNTERS pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc));
    return pmc.PeakWorkingSetSize / double(1ull << 30);
}
static double free_ram_gb() {
    MEMORYSTATUSEX m{}; m.dwLength = sizeof(m); GlobalMemoryStatusEx(&m);
    return m.ullAvailPhys / double(1ull << 30);
}
static std::string strip_think(const std::string& t) {
    static const std::regex re("<think>[\\s\\S]*?</think>\\s*");
    std::string r = std::regex_replace(t, re, "");
    size_t a = r.find_first_not_of(" \r\n\t"), b = r.find_last_not_of(" \r\n\t");
    return a == std::string::npos ? "" : r.substr(a, b - a + 1);
}
static std::string now_str() {
    std::time_t t = std::time(nullptr); char b[32]; std::tm tm{}; localtime_s(&tm, &t);
    std::strftime(b, sizeof b, "%Y-%m-%d %H:%M:%S", &tm); return b;
}

// ----------------------------------------------------------------------------- config
struct Config {
    std::string model;                                  // folder name under models/ or full path
    std::string chat_device = "NPU";
    std::string triage_device = "HETERO";
    std::vector<std::string> balance_devices = {"NPU", "GPU", "CPU"};
    int max_prompt_len = 2048;
};
static fs::path cfg_path() { return exe_dir() / "npu-lb.json"; }
static Config load_cfg() {
    Config c;
    std::ifstream f(cfg_path());
    if (f) {
        try {
            json j = json::parse(f);
            c.model = j.value("model", c.model);
            c.chat_device = j.value("chat_device", c.chat_device);
            c.triage_device = j.value("triage_device", c.triage_device);
            c.balance_devices = j.value("balance_devices", c.balance_devices);
            c.max_prompt_len = j.value("max_prompt_len", c.max_prompt_len);
        } catch (...) { std::cerr << "warning: could not parse npu-lb.json\n"; }
    }
    return c;
}
static void save_cfg(const Config& c) {
    json j = {{"model", c.model}, {"chat_device", c.chat_device}, {"triage_device", c.triage_device},
              {"balance_devices", c.balance_devices}, {"max_prompt_len", c.max_prompt_len}};
    std::ofstream(cfg_path()) << j.dump(2) << "\n";
}
static fs::path model_path(const std::string& m) {
    if (!m.empty() && fs::exists(fs::path(m) / "openvino_model.xml")) return m;
    fs::path p = exe_dir() / "models" / m;
    if (!m.empty() && fs::exists(p / "openvino_model.xml")) return p;
    if (m.empty() && fs::exists(exe_dir() / "models"))  // default: first model folder found
        for (auto& e : fs::directory_iterator(exe_dir() / "models"))
            if (e.is_directory() && fs::exists(e.path() / "openvino_model.xml")) return e.path();
    std::cerr << "Model folder not found: '" << m << "'. Use --model <dir> (an OpenVINO IR LLM, e.g. Qwen3-1.7B-int8-ov) "
              << "or put one under " << (exe_dir() / "models").string() << "\n";
    std::exit(2);
}

// ----------------------------------------------------------------------------- pipelines
static std::string resolve_device(const std::string& d) {
    std::string u = upper(d);
    if (u == "AUTO") return "AUTO:NPU,GPU,CPU";
    if (u == "HETERO") return "HETERO:GPU,CPU";
    if (u == "MULTI") return "MULTI:GPU,CPU";
    return d;
}
static std::unique_ptr<ov::genai::LLMPipeline> make_pipe(const std::string& device, const fs::path& model, const Config& cfg) {
    std::string dev = resolve_device(device);
    ov::AnyMap props;
    fs::path cache = exe_dir() / "cache";
    if (dev.find("NPU") != std::string::npos) {
        props["MAX_PROMPT_LEN"] = (int64_t)cfg.max_prompt_len;
        props["CACHE_DIR"] = cache.string();
    } else if (dev.find("GPU") != std::string::npos) {
        props["CACHE_DIR"] = cache.string();
    }
    return std::make_unique<ov::genai::LLMPipeline>(model.string(), dev, props);
}

struct Msg { std::string role, content; };
// ChatML (Qwen family). Qwen3: append /no_think so answers are short and fast.
static std::string chatml(const std::vector<Msg>& msgs, const std::string& model_name) {
    bool q3 = lower(model_name).find("qwen3") != std::string::npos;
    size_t last_user = std::string::npos;
    for (size_t i = 0; i < msgs.size(); ++i) if (msgs[i].role == "user") last_user = i;
    std::string s;
    for (size_t i = 0; i < msgs.size(); ++i) {
        s += "<|im_start|>" + msgs[i].role + "\n" + msgs[i].content;
        if (q3 && i == last_user) s += " /no_think";
        s += "<|im_end|>\n";
    }
    return s + "<|im_start|>assistant\n";
}

struct GenStats { std::string device; size_t tokens = 0; double ttft_ms = 0, tok_s = 0, wall_s = 0; };
static std::string run_generate(ov::genai::LLMPipeline& p, const std::string& prompt, size_t max_new, GenStats& st,
                                std::function<void(const std::string&)> on_tok = nullptr) {
    ov::genai::GenerationConfig gc;
    gc.max_new_tokens = max_new;
    gc.do_sample = false;
    auto t0 = Clock::now();
    ov::genai::StreamerVariant sv = std::monostate();
    if (on_tok) sv = std::function<ov::genai::StreamingStatus(std::string)>([&](std::string s) {
        on_tok(s); return ov::genai::StreamingStatus::RUNNING; });
    auto res = p.generate(prompt, gc, sv);
    st.wall_s = std::chrono::duration<double>(Clock::now() - t0).count();
    st.tokens = res.perf_metrics.get_num_generated_tokens();
    st.ttft_ms = res.perf_metrics.get_ttft().mean;
    st.tok_s = res.perf_metrics.get_throughput().mean;
    return res.texts.empty() ? "" : res.texts[0];
}

// One pipeline per device; each request goes to the least-used idle device (ties -> preference order).
class Balancer {
public:
    Balancer(const std::vector<std::string>& devices, const fs::path& model, const Config& cfg) : model_name_(model.filename().string()) {
        for (auto& d : devices) {
            try {
                auto t = Clock::now();
                auto p = make_pipe(d, model, cfg);
                devs_.push_back(std::make_unique<Dev>(Dev{d, std::move(p)}));
                std::printf("[balance] %s ready in %.1fs\n", d.c_str(), std::chrono::duration<double>(Clock::now() - t).count());
            } catch (const std::exception& e) {
                std::string m = e.what(); if (m.size() > 160) m.resize(160);
                std::printf("[balance] %s unavailable: %s\n", d.c_str(), m.c_str());
            }
        }
        if (devs_.empty()) { std::cerr << "No device could load the model\n"; std::exit(3); }
    }
    std::vector<std::string> names() const { std::vector<std::string> n; for (auto& d : devs_) n.push_back(d->name); return n; }
    size_t size() const { return devs_.size(); }
    std::map<std::string, int> done() const { std::map<std::string, int> m; for (auto& d : devs_) m[d->name] = d->done; return m; }

    std::string generate(const std::vector<Msg>& msgs, size_t max_new, GenStats& st) {
        Dev* d = nullptr;
        while (!d) {
            {
                std::lock_guard<std::mutex> g(pick_);
                for (auto& c : devs_) {
                    if (c->busy) continue;
                    if (!d || c->done < d->done) d = c.get();
                }
                if (d) d->busy = true;
            }
            if (!d) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        std::string out;
        try { out = run_generate(*d->pipe, chatml(msgs, model_name_), max_new, st); }
        catch (...) { d->busy = false; throw; }
        st.device = d->name; d->done++; d->busy = false;
        return out;
    }
private:
    struct Dev { std::string name; std::unique_ptr<ov::genai::LLMPipeline> pipe; std::atomic<bool> busy{false}; std::atomic<int> done{0};
                 Dev(std::string n, std::unique_ptr<ov::genai::LLMPipeline> p) : name(std::move(n)), pipe(std::move(p)) {}
                 Dev(Dev&& o) : name(o.name), pipe(std::move(o.pipe)) {} };
    std::vector<std::unique_ptr<Dev>> devs_;
    std::mutex pick_;
    std::string model_name_;
};

// ----------------------------------------------------------------------------- args
struct Args {
    std::string cmd;
    std::map<std::string, std::string> kv;
    std::string get(const std::string& k, const std::string& def = "") const { auto it = kv.find(k); return it == kv.end() ? def : it->second; }
    bool has(const std::string& k) const { return kv.count(k) > 0; }
};
static Args parse_args(int argc, char** argv) {
    Args a; if (argc > 1) a.cmd = lower(argv[1]);
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        if (k.size() > 1 && k[0] == '-') {
            k.erase(0, k.find_first_not_of('-')); k = lower(k);
            if (k == "d") k = "device"; if (k == "m") k = "model";
            std::string v = "1";
            if (i + 1 < argc && argv[i + 1][0] != '-') v = argv[++i];
            a.kv[k] = v;
        }
    }
    return a;
}

// ----------------------------------------------------------------------------- commands
static int cmd_devices() {
    ov::Core core;
    std::printf("OpenVINO %s\nDetected devices:\n", ov::get_openvino_version().buildNumber);
    for (auto& d : core.get_available_devices()) {
        std::string name = d;
        try { name = core.get_property(d, ov::device::full_name); } catch (...) {}
        std::printf("  %-6s %s\n", d.c_str(), name.c_str());
    }
    std::printf("Free RAM: %.1f GB\nSwitches for --device: NPU | GPU | CPU | AUTO | HETERO | MULTI | BALANCE\n", free_ram_gb());
    return 0;
}

static void print_result_line(const json& r) { std::printf("RESULT %s\n", r.dump().c_str()); std::fflush(stdout); }

// Runs ONE configuration in this process (so peak RSS is clean). `bench` spawns this per config.
static int cmd_bench_one(const Args& a) {
    Config cfg = load_cfg();
    std::string name = upper(a.get("device"));
    fs::path model = model_path(a.get("model", cfg.model));
    size_t n_tok = (size_t)std::stoi(a.get("tokens", "96"));
    std::vector<Msg> msgs = {{"system", "You are a helpful assistant."}, {"user", "Explain in detail how a SYN scan works and how Suricata detects it."}};
    json out = {{"config", name}, {"model", model.filename().string()}};
    try {
        auto t = Clock::now();
        if (name == "BALANCE") {
            Balancer bal(cfg.balance_devices, model, cfg);
            out["devices"] = bal.names();
            out["load_s"] = std::chrono::duration<double>(Clock::now() - t).count();
            GenStats w; for (size_t i = 0; i < bal.size(); ++i) bal.generate(msgs, 16, w);  // warm-up each device
            size_t n = 2 * bal.size(); std::vector<GenStats> sts(n); std::vector<std::thread> th;
            auto t1 = Clock::now();
            for (size_t i = 0; i < n; ++i) th.emplace_back([&, i] { bal.generate(msgs, n_tok, sts[i]); });
            for (auto& x : th) x.join();
            double wall = std::chrono::duration<double>(Clock::now() - t1).count(); size_t tok = 0; double best = 0;
            for (auto& s : sts) { tok += s.tokens; best = std::max(best, s.tok_s); }
            out["aggregate_tok_s"] = tok / wall; out["single_tok_s"] = best; out["tokens"] = tok; out["wall_s"] = wall;
            out["per_device"] = bal.done();
        } else {
            auto pipe = make_pipe(name, model, cfg);
            out["load_s"] = std::chrono::duration<double>(Clock::now() - t).count();
            std::string prompt = chatml(msgs, model.filename().string());
            GenStats w; run_generate(*pipe, prompt, 16, w);  // warm-up
            double tps = 0, ttft = 0; size_t tokens = 0;
            for (int i = 0; i < 3; ++i) { GenStats s; run_generate(*pipe, prompt, n_tok, s); tps += s.tok_s / 3; ttft += s.ttft_ms / 3; tokens = s.tokens; }
            out["single_tok_s"] = tps; out["aggregate_tok_s"] = tps; out["ttft_ms"] = ttft; out["tokens"] = tokens;
        }
        out["ok"] = true;
    } catch (const std::exception& e) {
        std::string m = e.what(); if (m.size() > 300) m = m.substr(m.size() - 300);
        out["ok"] = false; out["error"] = m;
    }
    out["peak_ws_gb"] = std::round(peak_ws_gb() * 100) / 100;
    print_result_line(out);
    return 0;
}

static std::string run_capture(const std::string& cmdline) {
    std::string out; FILE* p = _popen(("\"" + cmdline + "\" 2>&1").c_str(), "r");  // outer quotes for cmd.exe
    if (!p) return out; char buf[4096];
    while (std::fgets(buf, sizeof buf, p)) out += buf;
    _pclose(p); return out;
}
static std::string fnum(const json& j, const char* k, const char* f) {
    if (!j.contains(k) || !j[k].is_number()) return "-"; char b[32]; std::snprintf(b, sizeof b, f, j[k].get<double>()); return b;
}

static int cmd_bench(const Args& a, bool apply_defaults) {
    Config cfg = load_cfg();
    fs::path model = model_path(a.get("model", cfg.model));
    std::vector<std::string> configs = split(a.get("configs", "NPU,GPU,CPU,AUTO,HETERO,BALANCE"));
    std::string tokens = a.get("tokens", "96");
    fs::path outdir = a.get("out", (exe_dir() / "benchmarks").string()); fs::create_directories(outdir);
    std::string exe = (exe_dir() / "npu-lb.exe").string();
    std::vector<json> results;
    for (auto& c : configs) {
        double need = (upper(c) == "BALANCE") ? 3.5 : 1.0;
        for (int i = 0; i < 40 && free_ram_gb() < need; ++i) {
            std::printf("Waiting for RAM: %.1f GB free, need %.1f\n", free_ram_gb(), need); std::this_thread::sleep_for(std::chrono::seconds(15));
        }
        std::printf("== %s (%s)\n", c.c_str(), model.filename().string().c_str()); std::fflush(stdout);
        std::string cl = "\"" + exe + "\" bench-one --device " + c + " --model \"" + model.string() + "\" --tokens " + tokens;
        std::string o = run_capture(cl);
        size_t pos = o.rfind("RESULT ");
        if (pos == std::string::npos) { std::printf("no result:\n%s\n", o.substr(o.size() > 400 ? o.size() - 400 : 0).c_str()); continue; }
        try { json r = json::parse(o.substr(pos + 7, o.find('\n', pos) - pos - 7)); results.push_back(r);
              std::printf("%s\n", r.dump().c_str()); } catch (...) { std::printf("unparseable result\n"); }
    }
    std::string md = "| Config | OK | single tok/s | aggregate tok/s | TTFT ms | load s | peak RAM GB |\n|---|---|---|---|---|---|---|\n";
    for (auto& r : results)
        md += "| " + r.value("config", "?") + " | " + (r.value("ok", false) ? "yes" : "NO") + " | " + fnum(r, "single_tok_s", "%.1f") + " | " +
              fnum(r, "aggregate_tok_s", "%.1f") + " | " + fnum(r, "ttft_ms", "%.0f") + " | " + fnum(r, "load_s", "%.0f") + " | " + fnum(r, "peak_ws_gb", "%.2f") + " |\n";
    std::string stem = "bench_" + model.filename().string();
    std::ofstream(outdir / (stem + ".json")) << json(results).dump(2) << "\n";
    std::ofstream(outdir / (stem + ".md")) << md;
    std::printf("\n%s\nSaved to %s\n", md.c_str(), outdir.string().c_str());
    for (auto& r : results) if (!r.value("ok", false)) std::printf("  %s failed: %s\n", r.value("config", "?").c_str(), r.value("error", "").substr(0, 160).c_str());

    if (apply_defaults) {
        const json* best_single = nullptr; const json* best_agg = nullptr;
        for (auto& r : results) {
            if (!r.value("ok", false)) continue;
            if (r["config"] != "BALANCE" && (!best_single || r["single_tok_s"] > (*best_single)["single_tok_s"])) best_single = &r;
            if (!best_agg || r["aggregate_tok_s"] > (*best_agg)["aggregate_tok_s"]) best_agg = &r;
        }
        if (best_single && best_agg) {
            cfg.model = model.filename().string(); cfg.chat_device = (*best_single)["config"]; cfg.triage_device = (*best_agg)["config"];
            save_cfg(cfg);
            std::printf("Defaults saved -> chat: %s  triage: %s  (%s)\n", cfg.chat_device.c_str(), cfg.triage_device.c_str(), cfg_path().string().c_str());
        }
    }
    return 0;
}

static int cmd_chat(const Args& a) {
    Config cfg = load_cfg();
    std::string dev = a.get("device", cfg.chat_device);
    fs::path model = model_path(a.get("model", cfg.model));
    size_t max_tok = (size_t)std::stoi(a.get("max-tokens", "512"));
    std::string one_shot = a.get("prompt");
    std::string sys = "You are a concise, helpful assistant running locally on an Intel NPU/GPU/CPU.";
    std::unique_ptr<Balancer> bal; std::unique_ptr<ov::genai::LLMPipeline> pipe;
    std::printf("Loading %s on %s (first NPU/GPU load compiles the model and can take a minute)...\n", model.filename().string().c_str(), dev.c_str());
    bool balance = upper(dev) == "BALANCE";
    try {
        if (balance) bal = std::make_unique<Balancer>(cfg.balance_devices, model, cfg); else pipe = make_pipe(dev, model, cfg);
    } catch (const std::exception& e) {
        std::string m = e.what(); std::cerr << "Failed to load on " << dev << ": " << m.substr(m.size() > 300 ? m.size() - 300 : 0) << "\n";
        std::cerr << "Hint: the NPU needs a symmetric/channel-wise or int8 model; use --device GPU/CPU/AUTO for other models.\n"; return 3;
    }
    std::vector<Msg> hist = {{"system", sys}};
    std::printf("Ready on %s. Type /exit to quit, /reset to clear history.\n", dev.c_str());
    for (;;) {
        std::string u;
        if (!one_shot.empty()) u = one_shot; else { std::printf("\nYou> "); std::fflush(stdout); if (!std::getline(std::cin, u)) break; }
        if (u.empty()) continue; if (u == "/exit") break;
        if (u == "/reset") { hist.resize(1); std::printf("(history cleared)\n"); continue; }
        hist.push_back({"user", u});
        std::printf("AI> "); std::fflush(stdout);
        GenStats st; std::string text, acc; bool shown_any = false;
        if (balance) { text = bal->generate(hist, max_tok, st); std::printf("%s\n", strip_think(text).c_str()); }
        else { text = run_generate(*pipe, chatml(hist, model.filename().string()), max_tok, st,
                                   [&](const std::string& s) {
                                       acc += s;  // hide a leading <think>...</think> block while streaming
                                       if (!shown_any) { if (acc.rfind("<think>", 0) == 0) { size_t e = acc.find("</think>"); if (e == std::string::npos) return; acc = acc.substr(e + 8); }
                                                         size_t b = acc.find_first_not_of(" \r\n\t"); if (b == std::string::npos) return; acc = acc.substr(b); shown_any = true; }
                                       std::printf("%s", acc.c_str()); std::fflush(stdout); acc.clear(); }); std::printf("\n"); st.device = dev; }
        std::printf("[%s  %.1f tok/s  ttft %.0f ms  %zu tokens]\n", st.device.c_str(), st.tok_s, st.ttft_ms, st.tokens);
        hist.push_back({"assistant", strip_think(text)});
        if (hist.size() > 9) hist.erase(hist.begin() + 1, hist.end() - 8);
        if (!one_shot.empty()) break;
    }
    return 0;
}

// ---- Suricata eve.json alert triage
struct AlertGroup { int count = 0; std::string first, last; json ev; };
static std::string summarize(const AlertGroup& g) {
    const json& e = g.ev; const json al = e.value("alert", json::object());
    json d = {{"sid", al.value("signature_id", 0)}, {"signature", al.value("signature", "")}, {"category", al.value("category", "")},
              {"suricata_severity", al.value("severity", 0)}, {"action", al.value("action", "")}, {"proto", e.value("proto", "")},
              {"src", e.value("src_ip", "") + ":" + std::to_string(e.value("src_port", 0))},
              {"dest", e.value("dest_ip", "") + ":" + std::to_string(e.value("dest_port", 0))},
              {"count", g.count}, {"first_seen", g.first}, {"last_seen", g.last}};
    if (e.contains("app_proto")) d["app_proto"] = e["app_proto"];
    if (e.contains("payload_printable") && e["payload_printable"].is_string()) d["payload"] = e["payload_printable"].get<std::string>().substr(0, 200);
    return d.dump(-1, ' ', false, json::error_handler_t::replace);
}

static int cmd_triage(const Args& a) {
    Config cfg = load_cfg();
    std::string dev = a.get("device", cfg.triage_device);
    fs::path model = model_path(a.get("model", cfg.model));
    std::string path = a.get("eve");
    if (a.has("remote")) {  // pull the tail of eve.json over ssh
        path = (fs::temp_directory_path() / "eve-remote.json").string();
        std::string rp = a.get("remote-path", "/var/log/suricata/eve.json"), tail = a.get("tail", "5000");
        std::string cmd = "ssh -o BatchMode=yes " + a.get("remote") + " \"sudo -n tail -n " + tail + " " + rp + " 2>/dev/null || tail -n " + tail + " " + rp + "\" > \"" + path + "\"";
        std::printf("Pulling last %s events from %s:%s ...\n", tail.c_str(), a.get("remote").c_str(), rp.c_str());
        if (std::system(("\"" + cmd + "\"").c_str()) != 0 || !fs::exists(path) || fs::file_size(path) == 0) { std::cerr << "Could not read eve.json over ssh\n"; return 4; }
    }
    if (path.empty() || !fs::exists(path)) { std::cerr << "Give --eve <file> or --remote <ssh alias>\n"; return 4; }
    size_t max_alerts = (size_t)std::stoi(a.get("max-alerts", "50")), batch = (size_t)std::max(1, std::stoi(a.get("batch", "2")));

    std::vector<std::string> keys; std::map<std::string, AlertGroup> groups;
    std::ifstream f(path); std::string line;
    while (std::getline(f, line)) {
        json e = json::parse(line, nullptr, false);
        if (e.is_discarded() || e.value("event_type", "") != "alert") continue;
        const json al = e.value("alert", json::object());
        std::string key = std::to_string(al.value("signature_id", 0)) + "|" + e.value("src_ip", "") + "|" + e.value("dest_ip", "") + "|" + std::to_string(e.value("dest_port", 0));
        auto it = groups.find(key);
        if (it == groups.end()) { keys.push_back(key); it = groups.emplace(key, AlertGroup{0, e.value("timestamp", ""), "", e}).first; }
        it->second.count++; it->second.last = e.value("timestamp", "");
    }
    if (groups.empty()) { std::cerr << "No alert events found.\n"; return 4; }
    std::vector<AlertGroup*> items; for (auto& k : keys) { if (items.size() >= max_alerts) break; items.push_back(&groups[k]); }

    std::vector<std::vector<AlertGroup*>> batches;
    for (size_t i = 0; i < items.size(); i += batch) batches.emplace_back(items.begin() + i, items.begin() + std::min(items.size(), i + batch));

    bool balance = upper(dev) == "BALANCE";
    Balancer bal(balance ? cfg.balance_devices : std::vector<std::string>{dev}, model, cfg);
    std::printf("%zu unique alerts -> %zu batches on", items.size(), batches.size()); for (auto& n : bal.names()) std::printf(" %s", n.c_str()); std::printf("\n");

    const std::string SYS = "You are a SOC analyst triaging Suricata IDS alerts from a small isolated training lab "
        "(private lab LAN; hosts may include a deliberate attacker/analyst box). Be concise and factual. Do not invent details that are not in the alert.";
    auto make_prompt = [&](const std::vector<AlertGroup*>& b) {
        std::string u = "Triage these " + std::to_string(b.size()) + " Suricata alert(s). For EACH alert write markdown in exactly this format:\n"
            "### Alert N: <signature>\n- **What it is:** one or two sentences\n- **Likely severity:** Low/Medium/High/Critical + why\n"
            "- **True or false positive:** Likely TRUE / Likely FALSE / Unclear, with the reason (consider lab context)\n"
            "- **Suggested rule tweak:** one concrete suggestion (threshold, suppress, scope to HOME_NET, pass rule, etc.)\n";
        for (size_t i = 0; i < b.size(); ++i) u += "\nAlert " + std::to_string(i + 1) + " (seen " + std::to_string(b[i]->count) + "x): " + summarize(*b[i]);
        return std::vector<Msg>{{"system", SYS}, {"user", u}};
    };

    std::vector<std::string> texts(batches.size()); std::vector<GenStats> sts(batches.size());
    std::atomic<size_t> next{0}; std::mutex pm; auto t0 = Clock::now();
    std::vector<std::thread> workers;
    for (size_t w = 0; w < bal.size(); ++w) workers.emplace_back([&] {
        for (size_t i; (i = next.fetch_add(1)) < batches.size();) {
            texts[i] = strip_think(bal.generate(make_prompt(batches[i]), 220 * batches[i].size(), sts[i]));
            std::lock_guard<std::mutex> g(pm);
            std::printf("  batch %zu/%zu on %s: %zu tokens, %.1f tok/s\n", i + 1, batches.size(), sts[i].device.c_str(), sts[i].tokens, sts[i].tok_s); std::fflush(stdout);
        }});
    for (auto& w : workers) w.join();
    double wall = std::chrono::duration<double>(Clock::now() - t0).count(); size_t tot = 0; for (auto& s : sts) tot += s.tokens;

    char stamp[32]; std::time_t tt = std::time(nullptr); std::tm tm{}; localtime_s(&tm, &tt); std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", &tm);
    fs::path outp = a.get("out", (exe_dir() / "reports" / (std::string("triage-") + stamp + ".md")).string());
    fs::create_directories(outp.parent_path());
    std::ofstream o(outp);
    std::string devs; for (auto& n : bal.names()) devs += (devs.empty() ? "" : "+") + n;
    o << "# Suricata alert triage\n\nSource: `" << path << "`  \nModel: `" << model.filename().string() << "` on `" << devs << "`  \nGenerated: " << now_str()
      << " (local)  \nUnique alerts: " << items.size() << " | wall time " << (int)wall << "s | " << tot << " tokens (" << (wall > 0 ? tot / wall : 0) << " tok/s aggregate)\n\n"
      << "> AI-generated first-pass triage by a small local model. Verify before acting.\n\n";
    for (size_t i = 0; i < batches.size(); ++i) {
        o << "<!-- batch " << i + 1 << " via " << sts[i].device << " -->\n";
        for (auto* g : batches[i]) {
            const json al = g->ev.value("alert", json::object());
            o << "**[sid " << al.value("signature_id", 0) << "] " << g->ev.value("src_ip", "") << " -> " << g->ev.value("dest_ip", "") << ":" << g->ev.value("dest_port", 0)
              << " (x" << g->count << ", " << g->first << ")**\n\n";
        }
        o << texts[i] << "\n\n---\n\n";
    }
    std::printf("Report: %s\nAggregate %.1f tok/s over %.0fs\n", outp.string().c_str(), wall > 0 ? tot / wall : 0.0, wall);
    return 0;
}

static int usage() {
    std::printf(
        "npu-lb %s - OpenVINO NPU/GPU/CPU load balancer (Secured Cyber Solutions Ltd, non-commercial licence)\n\n"
        "  npu-lb devices                                  list NPU/GPU/CPU seen by OpenVINO\n"
        "  npu-lb bench   [--model DIR] [--configs NPU,GPU,CPU,AUTO,HETERO,BALANCE] [--tokens 96] [--out DIR]\n"
        "  npu-lb auto    [--model DIR]                    benchmark, then save the best chat/triage device to npu-lb.json\n"
        "  npu-lb chat    [--model DIR] [--device D] [--max-tokens N] [--prompt \"one shot\"]\n"
        "  npu-lb triage  --eve FILE | --remote SSH_ALIAS [--device D] [--model DIR] [--batch 2] [--max-alerts 50] [--out FILE]\n\n"
        "  --device (alias -Device / -d): NPU | GPU | CPU | AUTO | HETERO | MULTI | BALANCE (own least-busy scheduler across NPU,GPU,CPU)\n"
        "  --model: folder with an OpenVINO IR LLM (openvino_model.xml); default = first folder under .\\models\n", VERSION);
    return 1;
}

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    Args a = parse_args(argc, argv);
    try {
        if (a.cmd == "devices") return cmd_devices();
        if (a.cmd == "bench-one") return cmd_bench_one(a);
        if (a.cmd == "bench") return cmd_bench(a, false);
        if (a.cmd == "auto") return cmd_bench(a, true);
        if (a.cmd == "chat") return cmd_chat(a);
        if (a.cmd == "triage") return cmd_triage(a);
        if (a.cmd == "--version" || a.cmd == "version") { std::printf("npu-lb %s\n", VERSION); return 0; }
    } catch (const std::exception& e) { std::cerr << "error: " << e.what() << "\n"; return 5; }
    return usage();
}
