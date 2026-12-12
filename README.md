<p align="center">
  <img alt="Robot.cpp SO-101 demo" src="assets/readme/robotcpp-so101-demo.webp" width="880">
</p>

<p align="center">
  <a href="README_ZH.md">简体中文</a> | <strong>English</strong>
</p>

<h1 align="center">🤖 Robot.cpp</h1>

<h3 align="center">Run your robot model on any device, easily.</h3>

<p align="center">
  <a href="https://huggingface.co/robotcpp"><img alt="Hugging Face" src="https://img.shields.io/badge/HuggingFace-Model%20Zoo-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=black"></a>
  <a href="assets/readme/wechat-group.jpg"><img alt="WeChat" src="https://img.shields.io/badge/WeChat-Join%20Discussion%20Group-07C160?style=for-the-badge&logo=wechat&logoColor=white"></a>
</p>

<p align="center">
  <a href="https://github.com/Robot-cpp/robot.cpp/releases"><img alt="macOS release" src="https://img.shields.io/badge/macOS-Release%20Package-000000?style=for-the-badge&logo=apple&logoColor=white"></a>
  <a href="https://github.com/Robot-cpp/robot.cpp/releases"><img alt="Linux release" src="https://img.shields.io/badge/Linux-Release%20Package-FCC624?style=for-the-badge&logo=linux&logoColor=black"></a>
  <a href="https://github.com/Robot-cpp/robot.cpp/releases"><img alt="Windows release" src="https://img.shields.io/badge/Windows-Release%20Package-0078D6?style=for-the-badge&logo=windows&logoColor=white"></a>
</p>

<p align="center">
  <img alt="Robot.cpp overview" src="assets/readme/overview-en.png" width="880">
</p>

Robot.cpp is a lightweight on-device robot model inference framework built on top of llama.cpp. It inherits llama.cpp's zero-dependency and lightweight philosophy: robot model inference can run without complex Python dependency setup or PyTorch environment configuration. This makes Robot.cpp especially useful for cross-platform deployment and edge devices where environment setup is often painful.

The core concept in Robot.cpp is [`model-server`](robot_server/README.md), which provides the main unified model interface. In practice, you start `model-server`; it listens for robot inference requests, receives observations from the robot, runs the underlying model forward pass, and returns the generated action. To keep the system lightweight and dependency-free, the communication layer uses a custom TCP protocol.

For robot-side usage, this repository provides examples for both simulation and real hardware: LIBERO as a simulation template, and the low-cost SO-101 as a real-robot template. The project is organized around the following concepts:

* `model-client`: a client for communicating with `model-server`. It wraps the communication protocol and sends requests to `model-server`. We provide both C++ and Python clients.
* `policy`: an abstraction layer that uses `model-client` and connects it to a specific robot or simulation system. A policy receives observations from the robot platform, processes them, sends them through `model-client`, and returns the final action output. This layer hides the communication details and is easier to use.
* `platform`: a concrete robot platform responsible for sensor management and robot control.
* `robotcpp::Model`: the actual model runtime implementation. Different models are abstracted through polymorphism, so the upper layers see one unified interface. At the same time, Robot.cpp follows a modular design philosophy: each model is split into multiple GGUF modules, making it possible to use different precision, backend, thread, and other configurations for different model components.

We also provide two tools to support robot model development:

* [`hf2gguf`](tools/hf2gguf/README.md): converts safetensors checkpoints into the GGUF files used by this project.
* [`quant`](tools/quant/README.md): selectively quantizes arbitrary tensor groups in a model. Users only need to adjust a YAML plan to generate quantized GGUF files.

---

## 📰 News

* 🙌 **2026.11.09:** Robot.cpp now supports [**BitVLA**](https://github.com/ustcwhy/BitVLA) as its official inference framework, providing a lightweight inference implementation with I2S quantization. With two-image LIBERO inputs, latency is **39 ms per action chunk on RTX 3090**, delivering approximately **9.7× and 5.4× speedups** over the original PyTorch eager (377.8 ms) and `torch.compile` (209.2 ms) implementations, respectively. On **RTX 4090**, latency drops to **17 ms per action chunk**, equivalent to **58.8 Hz** action-chunk generation.
* 🙌 **2026.09.02:** Robot.cpp now supports the **StarVLA model family**! This update covers seven model variants built on Qwen3-VL / Qwen2.5-VL backbones with four policy architectures: OFT, GR00T, PI, and FAST. It also integrates the SimplerEnv Bridge evaluation workflow to support reproducible performance evaluation. On A100, Robot.cpp achieves 1.06–2.10× faster inference than the original StarVLA PyTorch `torch.compile` implementation (see [PR #11](https://github.com/Robot-cpp/robot.cpp/pull/11) for the full comparison), without requiring a Python or PyTorch runtime for inference deployment.
* 🎬 **2026.07.26:** We released a complete **step-by-step video walkthrough for SO-101**, guiding you through integrating SO-101 with Robot.cpp: [Deploy Robot.cpp on SO-101](https://www.bilibili.com/video/BV1iHKE6aEto/).
* **2026.07.09:** Robot.cpp v0.1.0 was released, providing prebuilt binaries, performance benchmarks, and SO-101 real-robot and LIBERO simulation examples.
* **2026.05.10:** We open-sourced [**pi0.cpp**](https://github.com/JJJYmmm/pi0.cpp), an early public prototype for lightweight local inference of the π0 robot policy model.

## 🚀 Quick Start

```bash
git clone https://github.com/Robot-cpp/robot.cpp
cd robot.cpp
git submodule update --init --recursive
./tools/apply_patches.sh
```

The launch scripts below configure and build `model-server` automatically. For
manual builds, see the
[Robot Server build instructions](robot_server/README.md#manual-build).

This section introduces three usage paths to help you quickly understand the repository:

* Starting `model-server` and connecting it to a minimal dummy `model-client`.
* Using `model-server` in a simulation platform, using LIBERO as the example.
* Using `model-server` on a real robot, using SO-101 as the example.

### 🔌 Start model-server and connect a dummy client

We use SmolVLA GGUF files as the example for starting `model-server`.

#### Step 0: Download a GGUF model

Download a sample GGUF model from Hugging Face: [huggingface.co/robotcpp/smolvla-so101-fp32](https://huggingface.co/robotcpp/smolvla-so101-fp32)

#### Step 1: Start model-server

There are two ways to start `model-server`.

##### Option 1: Download a prebuilt binary

For several platforms and configurations, we provide prebuilt `model-server` binaries on the [release page](https://github.com/Robot-cpp/robot.cpp/releases).

After downloading, run `model-server` like this:

```bash
./model-server \
  --model-type smolvla \
  --llm /path/to/smolvla-llm-f32.gguf \
  --mmproj /path/to/mmproj-smolvla-f32.gguf \
  --state-proj /path/to/state-proj-smolvla-f32.gguf \
  --action-expert /path/to/action-expert-smolvla-f32.gguf \
  --host 127.0.0.1 \
  --port 5555
```

##### Option 2: Build locally

For general local setups, we provide ready-to-use build-and-launch shells for three platforms. You can modify the environment variables inside the scripts, or override them directly with `export`. See [robot_server/README.md](robot_server/README.md) for details.

For example, from the repository root on Linux with CUDA:

```bash
export ROBOT_CPP_ROOT="$PWD"
export GGUF_DIR=/path/to/smolvla-so101-fp32
bash robot_server/shell/launch_robot_server_linux_cuda.sh
```

| Backend | macOS                                                   | Linux                                                    | Windows                                                     |
| ------- | ------------------------------------------------------- | -------------------------------------------------------- | ----------------------------------------------------------- |
| CUDA    | -                                                       | `robot_server/shell/launch_robot_server_linux_cuda.sh` | `robot_server/shell/launch_robot_server_windows_cuda.bat` |
| CPU     | `robot_server/shell/launch_robot_server_mac_cpu.sh`   | `robot_server/shell/launch_robot_server_linux_cpu.sh`  | `robot_server/shell/launch_robot_server_windows_cpu.bat`  |
| Metal   | `robot_server/shell/launch_robot_server_mac_metal.sh` | -                                                        | -                                                           |

When startup succeeds, you should see:

```text
[model-server] listening on 127.0.0.1:5555 model=smolvla
```

#### Step 2: Send one dummy request to model-server

After the server starts, it listens for requests. We provide a minimal example that sends a random observation request. You can use either Python or C++.

##### Minimal Python example

```bash
pip install numpy
python robot_client/examples/python/minimal_example.py
```

##### Minimal C++ example

We provide a build-to-run example in `robot_client/shell/cpp_client_example.sh`. Adjust these environment variables as needed:

| Environment variable | Default                                  | Purpose                                                                                        |
| -------------------- | ---------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `ROBOT_CPP_ROOT`   | unset; required                          | Repository root.                                                                               |
| `BUILD_DIR`        | `${ROBOT_CPP_ROOT}/build_robot_client` | C++ client CMake build directory.                                                              |
| `PORT`             | `5555`                                 | Server port used by the client.                                                                |
| `BUILD_CLIENT`     | `0`                                    | Whether to force rebuild the client. Set to `1` to rebuild even if the binary already exists. |
| `CMAKE_BIN`        | `cmake`                                | CMake command path, useful for selecting a custom CMake binary.                                |

Then run:

```bash
bash robot_client/shell/cpp_client_example.sh
```

### 🧪 Using model-server in simulation, using LIBERO as the example

See the [LIBERO simulation evaluation guide](eval/libero/README.md). To run
local StarVLA GGUF models on the WidowX Bridge tasks, see the
[SimplerEnv Bridge guide](eval/simpler_env/README.md).

### 🦾 Using model-server on real hardware, using SO-101 as the example

Step-by-step video tutorial: [Deploy Robot.cpp on SO-101](https://www.bilibili.com/video/BV1iHKE6aEto/).

See the [SO-101 deployment guide](eval/lerobot_so101/README.md).

---

## ⚡ Performance

We benchmark Robot.cpp on several platforms. Each measurement uses 5 warmup runs and 100 loop runs. The reported latency is the average time from receiving the image, through preprocessing and forward inference, to producing a usable action chunk, measured in milliseconds. SmolVLA and pi0 state projectors remain in f32 precision.

For SmolVLA / pi0 on LIBERO, the input contains two 256x256 images and an 8-dimensional state. For the SO-101 real-robot setting, the input contains one 224x224 image and a 6-dimensional state.

For SmolVLA preprocessing, we follow the official default setting: images are first resized to 512x512.

For StarVLA, the input contains one 224x224 image and no robot state. Qwen and
the multimodal projector use bf16; OFT, GR00T, PI, and PI_v3 policies use f32.
FAST stores its action codec in the policy GGUF.
The StarVLA A100 results use an A100-PCIE-40GB with 8 CPU threads,
`n_ctx=2048`, `n_batch=2048`, and noise seed 0.

The BitVLA LIBERO benchmark uses two resized and cropped 224×224 RGB images and an eight-dimensional state, and returns an 8×7 action chunk.
See robot_server/test/test_server_latency.sh for the benchmark.

| Model                       | Mac M4 Pro (CPU) | Mac M4 Pro (Metal) | RTX 4090 | RTX 3090 | RTX 3060    | A100 | Jetson AGX Orin |
| --------------------------- | ---------------: | -----------------: | -------: | -------: | ----------: | ---: | --------------: |
| smolvla@libero (bf16*)      |              527 |                216 |       28 |        — |         116 |   43 |             282 |
| smolvla@libero (f32)        |              577 |                236 |       32 |        — |         142 |   42 |             299 |
| smolvla@so-101 (bf16*)      |              339 |                145 |       23 |        — |          77 |   36 |             184 |
| smolvla@so-101 (f32)        |              396 |                158 |       24 |        — |          92 |   34 |             200 |
| pi0@libero (f32)            |             1839 |                710 |       83 |        — | OOM/offload |   71 |             956 |
| pi0@libero (bf16*)          |             1954 |                635 |       57 |        — |         267 |   66 |             498 |
| bitvla@libero (I2S)         |             1060 |                 —* |       17 |       39 |          87 |    — |               — |
| starvla/oft@bridge (bf16*)  |             1098 |                296 |        — |        — |           — |   50 |               — |
| starvla/groot@bridge (bf16*) |             1330 |                330 |        — |        — |           — |   54 |               — |
| starvla/pi_v3@bridge (bf16*) |             2466 |                440 |        — |        — |           — |  112 |               — |
| starvla/qwen25_oft@bridge (bf16*) |              905 |                280 |        — |        — |           — |   42 |               — |
| starvla/qwen25_groot@bridge (bf16*) |             1100 |                310 |        — |        — |           — |   51 |               — |
| starvla/qwen25_pi@bridge (bf16*) |             1230 |                400 |        — |        — |           — |  101 |               — |
| starvla/qwen25_fast@bridge (bf16*) |             2482 |               1561 |        — |        — |           — |  386 |               — |

> `bf16*`: on Mac, f16 results are used in place of bf16 because current Mac bf16 support is not ideal.
>
> `OOM/offload`: pi0@libero (f32) runs out of memory on RTX 3060 and triggers offload, so we do not report a latency number for now.
>
> **BitVLA on Metal:** I2S matrix multiplication can be accelerated with INT8 matrix multiplication. On our M4 Pro running macOS 15.6, the Metal INT8 paths we tested delivered lower peak throughput than CPU SME, limiting BitVLA’s performance advantage. We recommend the CPU backend for now. We are working to obtain additional devices to investigate this further and improve Metal support.

---

## 🧩 Model Zoo

This section lists converted GGUF models that can be used directly with `model-server` for smoke tests and quick starts. For your own real-world scenarios, we recommend using [`hf2gguf`](tools/hf2gguf/README.md) to generate your own GGUF models. Different components can also use different precisions; in practice, the best precision choice is often component-specific. In the SmolVLA / pi0 examples, the state projector stays in f32, while the other GGUF files follow the listed precision. You can mix and match them to explore better accuracy/performance tradeoffs. BitVLA I2S files also contain unquantized BF16/F32 tensors.

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Benchmark</th>
      <th>Original Python Model</th>
      <th>Precision</th>
      <th>GGUF Model</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3">SmolVLA</td>
      <td rowspan="3">SO-101</td>
      <td rowspan="3">-</td>
      <td>bf16</td>
      <td><a href="https://huggingface.co/robotcpp/smolvla-so101-bf16">smolvla-so101-bf16</a></td>
    </tr>
    <tr>
      <td>f16</td>
      <td><a href="https://huggingface.co/robotcpp/smolvla-so101-fp16">smolvla-so101-fp16</a></td>
    </tr>
    <tr>
      <td>f32</td>
      <td><a href="https://huggingface.co/robotcpp/smolvla-so101-fp32">smolvla-so101-fp32</a></td>
    </tr>
    <tr>
      <td rowspan="3">SmolVLA</td>
      <td rowspan="3">LIBERO</td>
      <td rowspan="3"><a href="https://huggingface.co/lerobot/smolvla_libero">lerobot/smolvla_libero</a></td>
      <td>bf16</td>
      <td><a href="https://huggingface.co/robotcpp/smolvla-libero-bf16">smolvla-libero-bf16</a></td>
    </tr>
    <tr>
      <td>f16</td>
      <td><a href="https://huggingface.co/robotcpp/smolvla-libero-f16">smolvla-libero-f16</a></td>
    </tr>
    <tr>
      <td>f32</td>
      <td><a href="https://huggingface.co/robotcpp/smolvla-libero-f32">smolvla-libero-f32</a></td>
    </tr>
    <tr>
      <td rowspan="3">pi0</td>
      <td rowspan="3">LIBERO</td>
      <td rowspan="3"><a href="https://huggingface.co/lerobot/pi0_libero_finetuned_v044">lerobot/pi0_libero_finetuned_v044</a></td>
      <td>bf16</td>
      <td><a href="https://huggingface.co/robotcpp/pi-libero-bf16">pi-libero-bf16</a></td>
    </tr>
    <tr>
      <td>f16</td>
      <td><a href="https://huggingface.co/robotcpp/pi0-libero-f16">pi0-libero-f16</a></td>
    </tr>
    <tr>
      <td>f32</td>
      <td><a href="https://huggingface.co/robotcpp/pi0-libero-f32">pi0-libero-f32</a></td>
    </tr>
    <tr>
      <td rowspan="2">StarVLA Qwen3-VL OFT</td>
      <td rowspan="2">Bridge</td>
      <td rowspan="2"><a href="https://huggingface.co/StarVLA/Qwen3VL-OFT-Bridge-RT-1">StarVLA/Qwen3VL-OFT-Bridge-RT-1</a></td>
      <td>bf16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen3-oft-bridge-bf16">starvla-qwen3-oft-bridge-bf16</a></td>
    </tr>
    <tr>
      <td>f16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen3-oft-bridge-f16">starvla-qwen3-oft-bridge-f16</a></td>
    </tr>
    <tr>
      <td rowspan="2">StarVLA Qwen3-VL GR00T</td>
      <td rowspan="2">Bridge</td>
      <td rowspan="2"><a href="https://huggingface.co/StarVLA/Qwen3VL-GR00T-Bridge-RT-1">StarVLA/Qwen3VL-GR00T-Bridge-RT-1</a></td>
      <td>bf16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen3-groot-bridge-bf16">starvla-qwen3-groot-bridge-bf16</a></td>
    </tr>
    <tr>
      <td>f16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen3-groot-bridge-f16">starvla-qwen3-groot-bridge-f16</a></td>
    </tr>
    <tr>
      <td rowspan="2">StarVLA Qwen3-VL PI_v3</td>
      <td rowspan="2">Bridge</td>
      <td rowspan="2"><a href="https://huggingface.co/StarVLA/Qwen3VL-PI_v3-Bridge-RT_1">StarVLA/Qwen3VL-PI_v3-Bridge-RT_1</a></td>
      <td>bf16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen3-pi-v3-bridge-bf16">starvla-qwen3-pi-v3-bridge-bf16</a></td>
    </tr>
    <tr>
      <td>f16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen3-pi-v3-bridge-f16">starvla-qwen3-pi-v3-bridge-f16</a></td>
    </tr>
    <tr>
      <td rowspan="2">StarVLA Qwen2.5-VL OFT</td>
      <td rowspan="2">Bridge</td>
      <td rowspan="2"><a href="https://huggingface.co/StarVLA/Qwen-OFT-Bridge-RT-1">StarVLA/Qwen-OFT-Bridge-RT-1</a></td>
      <td>bf16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen25-oft-bridge-bf16">starvla-qwen25-oft-bridge-bf16</a></td>
    </tr>
    <tr>
      <td>f16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen25-oft-bridge-f16">starvla-qwen25-oft-bridge-f16</a></td>
    </tr>
    <tr>
      <td rowspan="2">StarVLA Qwen2.5-VL GR00T</td>
      <td rowspan="2">Bridge</td>
      <td rowspan="2"><a href="https://huggingface.co/StarVLA/Qwen-GR00T-Bridge-RT-1">StarVLA/Qwen-GR00T-Bridge-RT-1</a></td>
      <td>bf16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen25-groot-bridge-bf16">starvla-qwen25-groot-bridge-bf16</a></td>
    </tr>
    <tr>
      <td>f16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen25-groot-bridge-f16">starvla-qwen25-groot-bridge-f16</a></td>
    </tr>
    <tr>
      <td rowspan="2">StarVLA Qwen2.5-VL PI</td>
      <td rowspan="2">Bridge</td>
      <td rowspan="2"><a href="https://huggingface.co/StarVLA/Qwen-PI-Bridge-RT-1">StarVLA/Qwen-PI-Bridge-RT-1</a></td>
      <td>bf16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen25-pi-bridge-bf16">starvla-qwen25-pi-bridge-bf16</a></td>
    </tr>
    <tr>
      <td>f16 + f32 policy</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen25-pi-bridge-f16">starvla-qwen25-pi-bridge-f16</a></td>
    </tr>
    <tr>
      <td rowspan="2">StarVLA Qwen2.5-VL FAST</td>
      <td rowspan="2">Bridge</td>
      <td rowspan="2"><a href="https://huggingface.co/StarVLA/Qwen-FAST-Bridge-RT-1">StarVLA/Qwen-FAST-Bridge-RT-1</a></td>
      <td>bf16 + codec</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen25-fast-bridge-bf16">starvla-qwen25-fast-bridge-bf16</a></td>
    </tr>
    <tr>
      <td>f16 + codec</td>
      <td><a href="https://huggingface.co/robotcpp/starvla-qwen25-fast-bridge-f16">starvla-qwen25-fast-bridge-f16</a></td>
    </tr>
    <tr>
      <td>BitVLA</td>
      <td>LIBERO-Spatial</td>
      <td><a href="https://huggingface.co/hongyuw/ft-bitvla-bitsiglipL-224px-libero_spatial-bf16">hongyuw/ft-bitvla-bitsiglipL-224px-libero_spatial-bf16</a></td>
      <td>I2S</td>
      <td><a href="https://huggingface.co/robotcpp/bitvla-libero-spatial-i2s">bitvla-libero-spatial-i2s</a></td>
    </tr>
    <tr>
      <td>BitVLA</td>
      <td>LIBERO-Object</td>
      <td><a href="https://huggingface.co/hongyuw/ft-bitvla-bitsiglipL-224px-libero_object-bf16">hongyuw/ft-bitvla-bitsiglipL-224px-libero_object-bf16</a></td>
      <td>I2S</td>
      <td><a href="https://huggingface.co/robotcpp/bitvla-libero-object-i2s">bitvla-libero-object-i2s</a></td>
    </tr>
    <tr>
      <td>BitVLA</td>
      <td>LIBERO-Goal</td>
      <td><a href="https://huggingface.co/hongyuw/ft-bitvla-bitsiglipL-224px-libero_goal-bf16">hongyuw/ft-bitvla-bitsiglipL-224px-libero_goal-bf16</a></td>
      <td>I2S</td>
      <td><a href="https://huggingface.co/robotcpp/bitvla-libero-goal-i2s">bitvla-libero-goal-i2s</a></td>
    </tr>
    <tr>
      <td>BitVLA</td>
      <td>LIBERO-Long / LIBERO-10</td>
      <td><a href="https://huggingface.co/hongyuw/ft-bitvla-bitsiglipL-224px-libero_long-bf16">hongyuw/ft-bitvla-bitsiglipL-224px-libero_long-bf16</a></td>
      <td>I2S</td>
      <td><a href="https://huggingface.co/robotcpp/bitvla-libero-long-i2s">bitvla-libero-long-i2s</a></td>
    </tr>
  </tbody>
</table>

---

## 🗂️ Repository Layout

Key directories:

```text
robot.cpp/
├── src/
│   ├── model-cli.cpp              # Debug/smoke entrypoint for invoking the Model layer from the command line
│   └── models/
│       ├── model.h                # Unified Model abstraction: predict / reset / type
│       ├── model_factory.cpp      # Creates concrete models from --model-type
│       ├── ggml_backend.*         # Shared ggml backend / buffer / scheduler abstractions
│       ├── gguf_loader.*          # Shared GGUF loading abstraction
│       ├── smolvla/               # SmolVLA runtime implementation
│       ├── pi0/                   # pi0 runtime implementation
│       ├── starvla/               # StarVLA Qwen / policy runtime implementation
│       └── bitvla/                # BitVLA I2S runtime implementation
├── robot_server/
│   ├── model-server.cpp           # Persistent daemon entrypoint; listens for local TCP requests
│   ├── protocol.*                 # Little-endian binary protocol
│   ├── session.* / socket.*       # Connections, packet I/O, and cross-platform socket wrappers
│   ├── model_adapter.*            # Glue between protocol observations and the Model layer
│   ├── shell/                     # macOS / Linux / Windows model-server launch scripts
│   └── test/                      # Tests and helper scripts
├── robot_client/
│   ├── cpp/                       # C++ model-client
│   ├── python/                    # Python model-client
│   ├── policy/                    # Policy wrappers for robot platforms / simulations
│   ├── examples/                  # Minimal client examples
│   └── shell/                     # Client build and run scripts
├── tools/
│   ├── hf2gguf/                   # Hugging Face checkpoint -> GGUF conversion tools
│   │   ├── smolvla/
│   │   ├── pi0/
│   │   ├── starvla/
│   │   └── bitvla/
│   └── quant/                     # YAML-plan-based selective GGUF tensor quantization tool
├── eval/
│   ├── base_platform.py           # Shared base class for real-robot platforms
│   ├── libero/                    # LIBERO simulation evaluation
│   ├── simpler_env/               # SimplerEnv WidowX / Bridge evaluation
│   └── lerobot_so101/             # SO-101 real-robot scripts and examples
└── third_party/
    ├── llama.cpp/                 # ggml / llama.cpp backend
    └── lerobot/                   # LeRobot dependency or reference code
```

---

## 🌱 Extension and Contribution

Robot.cpp welcomes community contributions for new model runtimes, platform adapters, evaluation flows, model conversion tools, and performance optimization. We aim to keep the core inference framework lightweight, cross-platform, and easy to reproduce, while allowing different robot models and platforms to connect through a unified interface.

If you want to extend this project, start with these documents:

* [How to add a new model](src/README.md)
* How to add a new platform: [real robot](eval/README.md), [simulation](eval/HOW_TO_ADD_NEW_SIM.md).

Issues and PRs are welcome. For larger model-architecture changes, protocol changes, or platform abstraction changes, we recommend opening an issue first to align on the interface boundary.

---

## 📝 Citation

Robot.cpp is developed by the VIPL-VSU group, Key Laboratory of AI Safety, Institute of Computing Technology, Chinese Academy of Sciences (CAS), Beijing 100190, China.

**Project Lead:** Chuyan Xiong ([@lxsy-xcy](https://github.com/lxsy-xcy))
**Corresponding Author:** Ruiping Wang ([wangruiping@ict.ac.cn](mailto:wangruiping@ict.ac.cn))

If you use Robot.cpp in your project, please cite the GitHub repository to acknowledge its ongoing development and contributors:

```bibtex
@misc{robotcpp2026,
    author = {Chuyan Xiong, Jie Huang, Sutong Wang, Hong Chang, Ruiping Wang},
    title = {Robot.cpp: Run Your Robot Model Easily on Any Device},
    howpublished = {\url{https://github.com/Robot-cpp/robot.cpp}},
    year = {2026}
}
```

---

## 📄 License

Robot.cpp source code is released under the Apache License, Version 2.0. See [LICENSE](LICENSE) for the full license text.

This repository also includes third-party open-source components, each under its own license. See the license files under `third_party/` for details.

---

## 🙏 Acknowledgements

Robot.cpp's design and implementation benefit from several excellent open-source projects:

* [llama.cpp](https://github.com/ggerganov/llama.cpp): provides lightweight local inference, the GGML/GGUF ecosystem, and cross-platform backend foundations. This project continues building robot model inference capabilities on top of its engineering philosophy and low-level runtime.
* [BitVLA](https://github.com/ustcwhy/BitVLA): provides the 1-bit VLA model, quantization method, and open-source checkpoints. The BitVLA runtime, GGUF conversion, and I2S weight packing in this project are based on its model and quantization implementation.
* [BitNet](https://github.com/microsoft/BitNet): the I2S weight packing format used for BitVLA in this project draws on the I2_S implementation in bitnet.cpp.
* [StarVLA](https://github.com/starVLA/starVLA): provides a modular VLA development framework, Qwen3-VL / Qwen2.5-VL model architectures, and Bridge checkpoints. The StarVLA runtime, GGUF conversion, and SimplerEnv evaluation flow in this project build on its open-source work.
* [LeRobot](https://github.com/huggingface/lerobot): provides reference implementations for robot data, policy training, and real-robot integration. The SO-101 real-robot example and parts of the evaluation flow in this project are inspired by the LeRobot ecosystem.
* [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO): provides robot simulation tasks and evaluation benchmarks. The LIBERO simulation evaluation flow in this project is based on its task environments and benchmark design.
* [SimplerEnv](https://github.com/simpler-env/SimplerEnv): provides real-to-sim robot evaluation environments. The StarVLA Bridge success-rate evaluation uses its WidowX task suite and official visual-matching assets.
* [OpenPI](https://github.com/Physical-Intelligence/openpi): provides the pi0 policy model and related open-source implementation. The pi0 runtime, conversion, and evaluation work in this project references OpenPI's model design.

Thanks to these projects and communities for their contributions to robot learning and on-device inference.
