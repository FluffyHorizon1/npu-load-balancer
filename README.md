# npu-load-balancer (`npu-lb.exe`)

A portable Windows command-line tool that runs a local LLM on whichever Intel **NPU / GPU / CPU** you have,
benchmarks every device and mode (`NPU`, `GPU`, `CPU`, `AUTO`, `HETERO`, `MULTI`) and adds its own **least-busy
scheduler (`BALANCE`)** that spreads requests across NPU + GPU + CPU at the same time. It ships local **chat** and
**Suricata `eve.json` alert triage**, with a `-Device` / `--device` switch on every command.

Built in C++ on the OpenVINO GenAI C++ runtime. The release build is a single folder (exe + OpenVINO DLLs +
VC++ runtime) that you can copy to another Windows x64 PC; nothing needs installing.

> **Licence: Secured Cyber Solutions Ltd Proprietary Licence - Non-Commercial** (see [LICENSE](LICENSE)).
> The source is viewable and free for personal, educational and non-commercial evaluation use. Commercial use,
> resale, sublicensing or inclusion in commercial products/services needs prior written permission from
> Secured Cyber Solutions Ltd. This is source-available software, not open source.

## Quick start (portable folder)

```powershell
# 1. unzip npu-lb-portable-win64.zip anywhere, then:
cd npu-lb
.\npu-lb.exe devices                          # lists NPU / GPU / CPU seen by OpenVINO

# 2. get a model (weights are NOT in this repo). Qwen3 0.6B int8 works on NPU, GPU and CPU:
pip install huggingface_hub
hf download OpenVINO/Qwen3-0.6B-int8-ov --local-dir models\Qwen3-0.6B-int8-ov

# 3. benchmark all devices and save the best defaults to npu-lb.json
.\npu-lb.exe auto --model models\Qwen3-0.6B-int8-ov

# 4. use it
.\npu-lb.exe chat   -Device NPU
.\npu-lb.exe chat   -Device BALANCE --prompt "Explain a SYN scan in one sentence."
.\npu-lb.exe triage --eve eve.json -Device BALANCE
.\npu-lb.exe triage --remote my-sensor           # tails /var/log/suricata/eve.json over ssh
```

`-Device`, `--device` and `-d` are all accepted. Values: `NPU | GPU | CPU | AUTO | HETERO | MULTI | BALANCE`.
`AUTO` = `AUTO:NPU,GPU,CPU`, `HETERO` = `HETERO:GPU,CPU`, `MULTI` = `MULTI:GPU,CPU`.
`BALANCE` loads one pipeline per device in `balance_devices` and gives each request to the least-used idle
device (devices that fail to load are skipped).

## Commands

| Command | What it does |
|---|---|
| `devices` | List devices, OpenVINO version, free RAM |
| `bench [--model DIR] [--configs NPU,GPU,CPU,AUTO,HETERO,BALANCE] [--tokens 96] [--out DIR]` | One clean process per config; writes `bench_<model>.json/.md` (tok/s, TTFT, load time, peak RAM) |
| `auto [--model DIR]` | `bench`, then writes the fastest single device (chat) and best aggregate (triage) to `npu-lb.json` |
| `chat [--device D] [--model DIR] [--max-tokens N] [--prompt "..."]` | Interactive chat (`/reset`, `/exit`) or one-shot |
| `triage --eve FILE \| --remote SSH_ALIAS [--device D] [--batch 2] [--max-alerts 50] [--out FILE]` | Groups Suricata alerts, triages them in batches (parallel across devices on `BALANCE`), writes a Markdown report |

Defaults live in `npu-lb.json` next to the exe (see `npu-lb.example.json`). Models are looked up under
`.\models\<name>` or via `--model <folder>`. Prompts use the ChatML template (Qwen family); Qwen3 runs in
`/no_think` mode.

## Build from source

Requirements: Visual Studio 2022 or Build Tools (C++ workload), and the **OpenVINO GenAI archive** for Windows
(2026.5.0.0) from <https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/2026.5/windows/>.
Extract it, then:

```bat
scripts\build.cmd C:\path\to\openvino_genai_windows_2026.5.0.0_x86_64
:: result: dist\npu-lb\  (npu-lb.exe + OpenVINO/TBB/VC++ runtime DLLs). Zip that folder to distribute it.
```

CMake/Ninja bundled with Visual Studio are used automatically.

## Benchmarks (Intel Core Ultra 7 256V: Arc 140V iGPU, Intel AI Boost NPU, 16 GB RAM)

Prompt: "Explain in detail how a SYN scan works and how Suricata detects it." 96 new tokens, greedy, mean of 3 runs
after warm-up. `BALANCE` = 2 requests per device submitted together (aggregate tok/s across all devices).
Peak RAM is the process peak working set. Measured with the C++ build, 2 Dec 2026, while other apps were open.

**Qwen3-0.6B-int8-ov** (recommended: works on every device, smallest RAM)

| Config | OK | single tok/s | aggregate tok/s | TTFT ms | load s | peak RAM GB |
|---|---|---|---|---|---|---|
| NPU | yes | 25.1 | 25.1 | 311 | 3 | 1.70 |
| GPU | yes | 107.1 | 107.1 | 11 | 8 | 1.19 |
| CPU | yes | 75.7 | 75.7 | 33 | 2 | 1.26 |
| AUTO | yes | 114.3 | 114.3 | 10 | 1 | 0.92 |
| HETERO | yes | 99.8 | 99.8 | 12 | 8 | 1.15 |
| BALANCE (NPU+GPU+CPU) | yes | 51.9 | 66.7 | - | 4 | 3.59 |

**Qwen3-1.7B-int8-ov**

| Config | OK | single tok/s | aggregate tok/s | TTFT ms | load s | peak RAM GB |
|---|---|---|---|---|---|---|
| NPU | yes* | 5.5 | 5.5 | 704 | 6 | 3.68 |
| GPU | yes | 47.1 | 47.1 | 24 | 19 | 2.30 |
| CPU | yes | 29.5 | 29.5 | 82 | 2 | 3.36 |
| AUTO | yes | 47.1 | 47.1 | 29 | 6 | 1.99 |
| HETERO | yes | 47.7 | 47.7 | 25 | 30 | 2.44 |
| BALANCE | yes | 34.2 | 23.1 | - | 11 | 5.74 |

\* On this machine/driver the 1.7B model **runs** on the NPU but its output was garbled in our tests; use the
0.6B int8 model for NPU, or the 1.7B model on GPU/CPU/AUTO.

**Qwen3-1.7B-int4-ov**: GPU 63.0 tok/s (1.75 GB). The NPU compiler **rejects** this model
(`Unsupported DynamicDequantizeOp ... u4`, asymmetric int4); the NPU needs int8 or symmetric channel-wise int4.

Takeaways: the GPU/AUTO is fastest for a single stream; the NPU is the slowest device here but runs the model
with the lowest GPU/CPU load, which is useful for always-on chat while the GPU/CPU stay free. `BALANCE` only beats
a single device when several requests are queued (e.g. triage batches) and costs the most RAM (one model copy per
device) - on a RAM-constrained PC use `AUTO`, or `NPU` for background work.

## Triage output

`triage` writes Markdown to `reports\triage-<timestamp>.md`. Output from a 0.6B model is a first-pass aid only;
always verify before acting.

## Notes

- Windows x64, Intel Core Ultra (NPU) recommended. GPU/CPU paths work on any OpenVINO-supported Intel hardware;
  the NPU path needs the Intel NPU driver installed on the target PC.
- Models are never committed (`.gitignore`); download them separately from Hugging Face (`OpenVINO/...-ov`).
- No telemetry, no network access at run time except `--remote` (uses your own `ssh`).
- Third-party components keep their own licences: OpenVINO / OpenVINO GenAI (Apache-2.0), nlohmann/json (MIT).

Copyright (c) 2026 Secured Cyber Solutions Ltd (UK company 15477675).

