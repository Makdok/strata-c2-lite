<img src="logo.svg" width="110" alt="The logo: an ant that carries a smiling block.">

# antchonk

**Mistral 5 Nano 95B-A7B on a single consumer graphics card: an NVIDIA RTX with 8 GB or more, or an RX 7900 XTX.**

An ant carries many times its own weight. Here, a card of 8 GB runs a model file of 28 GB, with the help of the RAM. It reads pictures too.

antchonk is an unofficial fork of [Strata](https://github.com/Niko1221/Strata) 0.2.43, with faster engine paths for the small GGUF files of this model: the [GSQ-RCO files](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) of ISTA-DASLab, and [Contour C2-Lite](https://huggingface.co/nivhypyr/Contour-C2-Lite-NemoChonk-Nano-95B-A7B-GGUF) by nivhypyr. Up to version 0.2 it was called strata-c2-lite.

## Your card

| You have | Go to | Tried on |
|---|---|---|
| NVIDIA RTX 30, 40 or 50 with 8 GB or more, 32 GB of RAM, Windows | **[rtx/](../rtx/README.md)** | an RTX 5060 8 GB, and an RTX 5070 12 GB [by a user](https://github.com/Makdok/antchonk/issues/1) |
| AMD RX 7900 XTX, Linux | **[amd/](../amd/README.md)** | an RX 7900 XTX 24 GB, [by a user](https://github.com/Makdok/antchonk/pull/2) |
| another card, another system or another model | [Strata](https://github.com/Niko1221/Strata) or [llama.cpp](https://github.com/ggml-org/llama.cpp) | |

**Which file?** The larger it is, the closer it is to the original model. With 32 GB of RAM:

| Card | File | Size | Score kept | Coding tasks solved |
|---|---|---:|---:|---:|
| 8 GB: RTX 3070, 4060, 5060 | `IQ2_XXS` | 28 GB | 95.8 % | 65 |
| 10 or 12 GB: RTX 3080, 3060, 4070, 5070 | `IQ2_S` | 34 GB | 98.7 % | 77 |
| 16 GB: RTX 4060 Ti, 4080, 5070 Ti, 5080 | `IQ3_XXS` | 37 GB | 99.8 % | 78 |
| 24 GB: RTX 3090, 4090, **RX 7900 XTX** | `IQ3_S` | 40 GB | 99.9 % | 79 |

With 48 GB of RAM or more, `IQ3_S` on every card. For an RTX card, `setup.ps1` looks at the card and the RAM and chooses by itself. The scores are those of [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF): the average of their five tests, against the original model, and DeepSWE 1.1, 113 long programming tasks of which the original solves 80. [More about the files](../rtx/README.md#which-file)

Each folder has a test that ends with a short report. [Paste yours in an issue](../../../issues/new/choose), good or bad: it is the most useful thing you can send.

## NVIDIA

<img src="../rtx/media/race.webp" width="560" alt="The same task on the same PC, recorded and replayed: this fork has read 17,651 tokens and answered after 16.7 seconds, llama.cpp after 47.1 seconds.">

| Same PC, same file (C2-Lite), same prompts | llama.cpp `b13665` | this fork |
|---|---:|---:|
| Read 18,000 tokens | 21 to 35 s | **5.3 to 5.8 s** |
| Read 58,000 tokens | 73 s | **16 s** |
| Reading speed | 520 to 880 tok/s | **3,200 to 3,600 tok/s** |
| Writing speed | 31 to 39 tok/s | **78 to 97 tok/s** |

RTX 5060 8 GB, Ryzen 7 5700X, 32 GB of DDR4-3200, Windows 11, 24 December 2026, through each program's server with [bench.py](../rtx/bench.py). llama.cpp ran with the best of the ten settings I tried, without its MTP drafts, which made it slower here. [All the runs](../rtx/HOW-IT-WORKS.md#8-speed)

With the smallest file of ISTA-DASLab, against Strata 0.2.44, the latest version of the engine this fork is made from:

| Same PC, same file (`IQ2_XXS`), same prompts | Strata 0.2.44 | this fork |
|---|---:|---:|
| Read 18,000 tokens | 16 to 18 s | **5.4 to 6.2 s** |
| Read 58,000 tokens | 52 s | **17 s** |
| Writing speed | 29 to 41 tok/s | **96 to 142 tok/s** |

Same day for both, 26 December. Once, one of my reads of 18,000 tokens took 12.9 s, for a reason I did not find. [The details](../rtx/HOW-IT-WORKS.md#0-since-version-02)

**Is it still the same model?** The weights are not changed. The probabilities of the next token were compared with those of llama.cpp, on texts of 200 to 250,000 tokens for C2-Lite and of 200 to 20,000 for `IQ2_XXS` and `IQ2_S`. The gap is 0.8 to 1.2 times the one llama.cpp has with itself when only its batch size changes. One answer can still differ from another, as it does between two settings of llama.cpp. [How it was checked](../rtx/HOW-IT-WORKS.md) · [Check it yourself](../rtx/verify/README.md)

### Start

1. Download the zip of the [latest release](../../../releases) and unpack it.
2. Open PowerShell in its folder. This looks at your card and your RAM, takes the best file they can hold (28 to 40 GB), and downloads it:

```powershell
powershell -ExecutionPolicy Bypass -File rtx\setup.ps1 -Download
```

3. Start it, and stop it when you are done:

```powershell
powershell -ExecutionPolicy Bypass -File rtx\start.ps1
```

```powershell
powershell -ExecutionPolicy Bypass -File rtx\stop.ps1
```

The chat page is <http://127.0.0.1:8093>. For a coding tool, the address is `http://127.0.0.1:8093/v1` and the model `nemochonk-nano-95b-a7b`. Everything else is in [the instructions](../rtx/README.md).

With 32 GB of RAM, the model takes almost all of it: close the browser and the games first. One request at a time.

## AMD

On an RX 7900 XTX with `IQ3_S`, [toreanjoel](https://github.com/Makdok/antchonk/pull/2) measured 3,673 tok/s to read 32,000 tokens, against 1,625 with the kernels of Strata in the same program, and 147 to 158 tok/s to write short answers. The code that makes it write that fast is theirs. [All the figures, and how to build it](../amd/README.md)

## What is different from Strata

Two engines, side by side, both made from the `ncx` engine of Strata: [`ncx`](../engine/src/nemochonk/ncx) for NVIDIA cards and [`ncx_amd`](../engine/src/nemochonk/ncx_amd) for the RX 7900 XTX.

- **NVIDIA**: the three weight formats of C2-Lite that Strata does not read (Q2_K, Q5_K and Q6_K), new kernels for the mixes of formats of these files, on the card and on the processor, experts on the card chosen by the conversation, very long prompts read in parts, and drafts from the MTP block of the C2-Lite file. [How it works](../rtx/HOW-IT-WORKS.md)
- **AMD**: new kernels to read prompts. The faster writing is by toreanjoel. [What changed](../amd/README.md#what-changed)
- **The server** got a few corrections for this model. [The list](../rtx/HOW-IT-WORKS.md#6-server)

The code was written with Claude (Anthropic). Each kernel was compared with a reference, and read again by a model from another vendor. The AMD writing code is by toreanjoel: on the emulator, its kernels give the same bits as the ones they replace. The README of Strata is [unchanged](../README.md).

## Thanks

- [Niko1221](https://github.com/Niko1221/Strata) and everyone who works on Strata. The engine, the server and the chat page are theirs. If this fork is useful to you, [support them](https://github.com/sponsors/Niko1221).
- [toreanjoel](https://github.com/toreanjoel), who ran the AMD engine on a real card and made it write faster.
- gingertonik and LeandrosCatania ([#10480](https://github.com/Niko1221/Strata/issues/10480)) and brandostrong ([#10579](https://github.com/Niko1221/Strata/pull/10579)), who first showed that Strata's server can read long prompts in wide passes. The code here is another one, the idea is theirs.
- [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) and [nivhypyr](https://huggingface.co/nivhypyr) for the model files, and [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) for the model.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), the reference for every check. None of its code is in the engine paths added here.

MIT licence, like Strata. The weights are not here and have their own licences. Not affiliated with Strata, Mistral, ISTA-DASLab, NVIDIA or AMD.
