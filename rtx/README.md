# Running Mistral 5 Nano 95B-A7B on an RTX card

How to install, start, stop and measure it. How the engine works and how it was checked: [HOW-IT-WORKS.md](HOW-IT-WORKS.md).

## You need

- **An NVIDIA RTX 30, 40 or 50 card with 8 GB or more.** Tried on an RTX 5060 8 GB, and by a user on an RTX 5070 12 GB: see [Another card](#another-card).
- **32 GB of RAM or more.** With 32 GB the model takes almost all of it.
- **Windows 10 or 11, 64-bit** (tried on Windows 11) and an NVIDIA driver 576.57 or newer (tried with 621.47).
- 33 to 46 GB of free disk space, on an SSD.

## Install

1. Download the zip from the [releases](../../../releases) and unpack it where you like. Or clone this repository and [build the engine](#build-the-engine).
2. Open PowerShell in that folder:

```powershell
powershell -ExecutionPolicy Bypass -File rtx\setup.ps1 -Download
```

It looks at the card and the RAM, chooses the model file, downloads it and checks it. It also takes the picture reader (1.7 GB), the drafter for cards of 11 GB or more (1.1 GB), three CUDA libraries from NVIDIA's packages on PyPI (557 MB), and Python from nuget.org when the PC has none. Everything stays in the `rtx` folder, without administrator rights. To uninstall, delete the folder.

A download that was cut goes on from where it stopped: run the same command again. `-Folder D:\models` puts the files elsewhere, or finds the ones you already have.

## Which file

The model comes in several sizes. The larger the file, the closer it is to the original model. `setup.ps1` takes the closest one that your card and your RAM hold together:

| Card | 32 GB of RAM | 48 GB or more |
|---|---|---|
| 8 GB: RTX 3070, 4060, 5060 | `IQ2_XXS` | `IQ3_S` |
| 10 or 12 GB: RTX 3080, 3060, 4070, 5070 | `IQ2_S` | `IQ3_S` |
| 16 GB: RTX 4060 Ti, 4080, 5070 Ti, 5080 | `IQ3_XXS` | `IQ3_S` |
| 24 GB: RTX 3090, 4090 | `IQ3_S` | `IQ3_S` |

The RX 7900 XTX has 24 GB too, and takes `IQ3_S`. Its engine is another one, for Linux, and the file is downloaded by hand: [amd/](../amd/README.md).

On 8 GB with 32 GB of RAM, `IQ2_S` runs too (`setup.ps1 -Model IQ2_S`), with one expert in six left on the SSD. It is closer to the original and writes slower: 71 to 98 tokens per second on my PC, where `IQ2_XXS` gives 98 to 142. It needs an NVMe SSD.

| File | Size | Same first choice as the original model | When the original is sure (90 % or more) | DeepSWE 1.1, the original: 70.8 % |
|---|---:|---:|---:|---:|
| `IQ3_S` | 40.0 GB | 92.9 % | 99.98 % | 69.9 % |
| `IQ3_XXS` | 37.0 GB | 92.3 % | 99.98 % | 69.0 % |
| `IQ2_S` | 34.1 GB | 91.3 % | 99.95 % | 68.1 % |
| `IQ2_XS` | 31.1 GB | not measured | | 60.2 % |
| `IQ2_XXS` | 28.1 GB | 87.6 % | 99.80 % | 57.5 % |
| `C2-Lite` | 29.4 GB | 83.3 % | 99.07 % | not measured |

DeepSWE, long programming tasks, is what small files lose most: these numbers are those of [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF). On their four other tests, `IQ2_XXS` keeps 94.8 % of the original's points or more. `setup.ps1` never chooses `IQ2_XS`: 3 GB more than `IQ2_XXS`, and not better on average.

The two columns about first choices were measured here with llama.cpp, on 21,913 tokens of replies. The first choice is the token the model finds most likely. Where the original hesitates between two words, another choice is not a mistake: the second of these columns only counts the places where it does not hesitate.

`setup.ps1 -Model IQ3_XXS` takes another one, and `-Model D:\models\file.gguf` a file you already have. The first five are the [GSQ-RCO files](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) of ISTA-DASLab, the last one is [Contour C2-Lite](https://huggingface.co/nivhypyr/Contour-C2-Lite-NemoChonk-Nano-95B-A7B-GGUF) by nivhypyr. The [drafter and the picture reader](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) are those of Strata. The weights are not in this repository and have their own licences, on those pages.

## Use

Close the games first, and the browser too when the PC has 32 GB of RAM.

```powershell
powershell -ExecutionPolicy Bypass -File rtx\start.ps1
```

```powershell
powershell -ExecutionPolicy Bypass -File rtx\stop.ps1
```

| | |
|---|---|
| Chat page | <http://127.0.0.1:8093> |
| OpenAI API | `http://127.0.0.1:8093/v1`, model `nemochonk-nano-95b-a7b`, any key |
| Anthropic API | `http://127.0.0.1:8093` |

Only this PC can reach it. It is ready in 15 to 90 seconds. One request at a time: the others wait.

## Settings

| `start.ps1` | |
|---|---|
| `-Effort low`, `high` or `max` | how long the model thinks; its own default is `high` |
| `-Context 131072` | a smaller context. Short conversations do not get faster: the memory of the context grows with the conversation |
| `-NoPictures` | pictures are refused |
| `-Port 8100` | another port |
| `-Set NCX_NAME=VALUE` | a switch of the engine, listed in [HOW-IT-WORKS.md](HOW-IT-WORKS.md) |

`config.json` keeps the permanent settings. `max_tokens` is the longest answer when the application does not ask for a number: 64,000 tokens, thinking included. This model can think for a long time, so a low limit cuts it before the answer. If the thinking goes on, the server warns the model at about two thirds of the limit, closes the thinking at three quarters, and the model answers with what it has.

`drafter` in `config.json`: `auto` uses the drafter on cards of 11 GB or more, as Strata does. On my 8 GB card it makes the model write slower. `on` and `off` choose for you; after `on`, run `setup.ps1 -Download` again.

`conversations_mib` is the RAM that keeps the other conversations while one is running, so that they come back at once: 1.1 GB for 100,000 tokens. `auto` takes 1 to 8 GB, depending on what the model leaves. 0 keeps only the last one, and the others are read again.

`keep_past_reasoning` leaves the thinking of the earlier turns in the prompt. Do not turn it off for programming: [the same file loses 18 points on DeepSWE without it](https://unsloth.ai/docs/models/mistral-5-nemochonk).

`pictures` says how pictures are read. With `auto`, the picture reader stays on the disk, and the card takes it from there for each picture, then gives the room back: the model has as much memory as without it. On my RTX 5060, a 1280 x 720 screenshot takes about 6 seconds with a short answer, 3 of them to read it, and a picture of 1540 x 1155 about 12. Larger ones are reduced first. `gpu` keeps the reader on the card: it takes the place of about 2 GB of experts, and saves 0.03 to 0.15 s per picture. `cpu` reads them on the processor: 1.7 GB of RAM, and 1 min 45 for the larger picture (Ryzen 7 5700X).

## Check and measure

```powershell
powershell -ExecutionPolicy Bypass -File rtx\test.ps1
```

5 to 10 minutes, with the model stopped. It reads the same texts with the kernels of Strata and with those of this fork and compares the answers, measures both, then measures the server. It ends with a short report to paste: a report from another card is the most useful thing you can send, whatever the numbers are.

While the model runs, `rtx\.venv\Scripts\python.exe rtx\bench.py` measures the server alone. `--sizes 18000,58000,115000,235000` adds long prompts.

## Build the engine

You need the CUDA Toolkit 12.9 and Visual Studio 2022, or its Build Tools, with "Desktop development with C++".

```powershell
powershell -ExecutionPolicy Bypass -File rtx\build.ps1
```

Then run `setup.ps1` as above. The engine is built for the card of this PC. `build.ps1` says at its top how to build it for several cards, and how to build the test programs.

## Another card

The ready-made engine contains code for RTX 30, 40 and 50 cards, and each card takes its own. `setup.ps1` refuses older ones. Everything was checked on an RTX 5060 8 GB. A user measured version 0.2 on an RTX 5070 12 GB: [4,555 to 5,147 tok/s read, 120 to 129 written](https://github.com/Makdok/antchonk/issues/1), with C2-Lite. The rest of this list comes from reading the code, except the answers of the RTX 30 and 40 code:

| | |
|---|---|
| 12 to 24 GB | The same path, with more experts on the card: faster, and with a file closer to the original. |
| RTX 5090, 32 GB | The smaller files fit whole, and the engine takes Strata's path for writing then. Never run. |
| RTX 40 and 30 | The same path as RTX 50. Their code was run on the RTX 5060, whose driver can compile it again: the answers are [as close to llama.cpp](HOW-IT-WORKS.md#7-faithfulness). It never ran on one of these cards. |
| RTX 20 and older | No. The new kernels need compute capability 8.0. |
| AMD, Intel | No. For an RX 7900 XTX, see [amd/](../amd/README.md). For the others, [Strata](https://github.com/Niko1221/Strata). |

## Another file

`setup.ps1 -CheckHash` compares your file with the published SHA-256 (in [models.json](models.json)). A conversion of the same model that is not in the list will probably be refused, with a message:

- by `setup.ps1`, if its tokenizer or its chat template is not the one of these files;
- by the engine, if the constants of its header differ, or if it holds tensors of a type it does not know.

## When something goes wrong

The logs are `rtx\data\server.log` and `rtx\data\engine.log`.

| | |
|---|---|
| Slow from the start | Another program holds the card or the RAM. `start.ps1` says how much was free. |
| Windows blocks the engine | Smart App Control, on some Windows 11 PCs, refuses any program that is not signed, and allows no exception. [Build the engine](#build-the-engine) or use another PC: I do not advise turning it off for this. |
| Slow after a while | Windows ran short of RAM, and the engine gave some of it back. Close programs, then restart it. Or take a smaller file. |
| The answer stops and the engine starts again | Windows had no RAM left to run a command of the card, so the engine stopped rather than write a wrong text. `engine.log` says so. |
| "Port 8093 is taken" | `start.ps1 -Port 8100` |
