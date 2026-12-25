# Running Contour C2-Lite

How to install, start, stop and measure it. How the engine works and how it was checked: [HOW-IT-WORKS.md](HOW-IT-WORKS.md).

## You need

- **An NVIDIA RTX 30, 40 or 50 card with 8 GB or more.** Only an RTX 5060 8 GB was tried: see [Another card](#another-card).
- **32 GB of RAM**, with about 22 GiB free when the model starts. It takes almost all of it.
- **Windows 10 or 11, 64-bit** (tried on Windows 11) and an NVIDIA driver 576.57 or newer (tried with 621.47).
- Python 3.10 or newer, 64-bit. If it is missing: `winget install Python.Python.3.13`, then open a new terminal.
- 32 GB of free disk space, on an SSD. The model file alone is 29.4 GB.

## Install

1. Download [`Contour-C2-Lite-95B-A7B-MTP.gguf`](https://huggingface.co/nivhypyr/Contour-C2-Lite-NemoChonk-Nano-95B-A7B-GGUF). The weights are not in this repository and have their own licence, on that page.
2. Download the zip from the [releases](../../../releases) and unpack it where you like. Or clone this repository and [build the engine](#build-the-engine).
3. Open PowerShell in that folder:

```powershell
powershell -ExecutionPolicy Bypass -File c2-lite\setup.ps1 -Model D:\models\Contour-C2-Lite-95B-A7B-MTP.gguf
```

It looks at the PC, makes a private Python environment, takes three CUDA libraries from NVIDIA's packages on PyPI (557 MB) and writes the tokenizer from the GGUF. Everything stays in the `c2-lite` folder, without administrator rights. To uninstall, delete the folder.

## Use

Close the browser and the games first.

```powershell
powershell -ExecutionPolicy Bypass -File c2-lite\start.ps1
```

```powershell
powershell -ExecutionPolicy Bypass -File c2-lite\stop.ps1
```

| | |
|---|---|
| Chat page | <http://127.0.0.1:8093> |
| OpenAI API | `http://127.0.0.1:8093/v1`, model `c2-lite`, any key |
| Anthropic API | `http://127.0.0.1:8093` |

Only this PC can reach it. It is ready in 20 to 25 seconds on the test PC, more the first time after Windows starts, when the file is not in memory yet. One request at a time: the others wait.

## Settings

| `start.ps1` | |
|---|---|
| `-Effort low`, `high` or `max` | how long the model thinks; its own default is `high` |
| `-Context 131072` | a smaller context. Short conversations do not get faster: the memory of the context grows with the conversation |
| `-Port 8100` | another port |
| `-Set NCX_NAME=VALUE` | a switch of the engine, listed in [HOW-IT-WORKS.md](HOW-IT-WORKS.md) |

`config.json` keeps the permanent settings. `max_tokens` is the longest answer when the application does not ask for a number: 64,000 tokens, thinking included. This model can think for a long time, so a low limit cuts it before the answer. If the thinking goes on, the server warns the model at about two thirds of the limit, closes the thinking at three quarters, and the model answers with what it has.

## Measure

```powershell
c2-lite\.venv\Scripts\python.exe c2-lite\bench.py
```

It takes about a minute and prints a table ready to paste. `--sizes 18000,58000,115000,235000` adds the long ones. Numbers from another PC are the most useful thing you can send: open an issue, whatever they are.

## Build the engine

You need the CUDA Toolkit 12.9 and Visual Studio 2022, or its Build Tools, with "Desktop development with C++".

```powershell
powershell -ExecutionPolicy Bypass -File c2-lite\build.ps1
```

Then run `setup.ps1` as above. The engine is built for the card of this PC. `build.ps1` says at its top how to build it for several cards, and how to build the test programs.

## Another card

The ready-made engine contains code for RTX 30, 40 and 50 cards, and each card takes its own. `setup.ps1` refuses older ones. Only the RTX 5060 8 GB was tried. The rest of this list comes from reading the code, except the answers of the RTX 30 and 40 code:

| | |
|---|---|
| RTX 50 with 8 to 24 GB | The same path, with more experts on a larger card. |
| RTX 5090, 32 GB | The whole model fits, and the engine takes Strata's path for that. It was never run with this file. |
| RTX 40 and 30 | The same path as RTX 50. Their code was run on the RTX 5060, whose driver can compile it again: the answers are [as close to llama.cpp](HOW-IT-WORKS.md#7-faithfulness). It never ran on one of these cards, so nobody knows how fast it is there. |
| RTX 20 and older | No. The new kernels need compute capability 8.0. |
| AMD, Intel | No. The AMD build of this engine does not work in this fork: use [Strata](https://github.com/Niko1221/Strata). |

## Another file

The engine was checked with one file, the one above (SHA-256 `b78eb872bc4002e8dbefcbc2ea44519dfe0117192266f721372f0139f30cc3eb`). `setup.ps1 -CheckHash` compares yours.

Another conversion of the same model will probably be refused, with a message:

- by `setup.ps1`, if its tokenizer or its chat template is not the one of this file;
- by the engine, if the constants of its header differ, or if it holds F16, Q3_K or Q4_0 tensors, or experts in Q5_K or Q6_K.

The new kernels for the experts cover IQ1_S, IQ2_XXS, IQ2_XS, IQ3_XXS and Q2_K. Strata's do the work for the other types. A file without the MTP block also needs `--spec 1 --dmtp5 gguf` taken out of `engine_args` in `config.json`.

## When something goes wrong

The logs are `c2-lite\data\server.log` and `c2-lite\data\engine.log`.

| | |
|---|---|
| Slow from the start | Another program holds the card or the RAM. `start.ps1` says how much was free. |
| Windows blocks the engine | Smart App Control, on some Windows 11 PCs, refuses any program that is not signed, and allows no exception. [Build the engine](#build-the-engine) or use another PC: I do not advise turning it off for this. |
| Slow after a while | Windows ran short of RAM, and the engine gave up to 5.5 GiB back to it. Close programs, then restart it. |
| The answer stops and the engine starts again | Windows had no RAM left to run a command of the card, so the engine stopped rather than write a wrong text. `engine.log` says so. |
| "Port 8093 is taken" | `start.ps1 -Port 8100` |
