# strata-c2-lite

**Mistral 5 Nano 95B-A7B on an 8 GB graphics card and 32 GB of RAM, under Windows.**

An unofficial fork of [Strata](https://github.com/Niko1221/Strata), with an engine path written for one file: [Contour C2-Lite](https://huggingface.co/nivhypyr/Contour-C2-Lite-NemoChonk-Nano-95B-A7B-GGUF), a 2.4-bit GGUF made by nivhypyr.

<img src="../c2-lite/media/race.webp" width="560" alt="The same task on the same PC, recorded and replayed: this fork has read 17,651 tokens and answered after 16.7 seconds, llama.cpp after 47.1 seconds.">

| Same PC, same file, same prompts | llama.cpp `b13665` | this fork |
|---|---:|---:|
| Read 18,000 tokens | 21 to 35 s | **5.3 to 5.8 s** |
| Read 58,000 tokens | 73 s | **16 s** |
| Reading speed | 520 to 880 tok/s | **3,200 to 3,600 tok/s** |
| Writing speed | 31 to 39 tok/s | **78 to 97 tok/s** |

Longer, this fork alone: 113,000 tokens read in 33 s, 238,000 in 80 s, then written at 85 and 66 tok/s.

RTX 5060 8 GB, Ryzen 7 5700X, 32 GB of DDR4-3200, Windows 11, 24 December 2026, through each program's server with [bench.py](../c2-lite/bench.py). llama.cpp ran with the best of the ten settings I tried, without its MTP drafts, which made it slower here. [All the runs](../c2-lite/HOW-IT-WORKS.md#8-speed)

**Is it still the same model?** The weights are not changed. The probabilities of the next token were compared with those of llama.cpp on texts of 200 to 250,000 tokens. The gap is 0.9 to 1.2 times the one llama.cpp has with itself when only its batch size changes. One answer can still differ from another, as it does between two settings of llama.cpp. [How it was checked](../c2-lite/HOW-IT-WORKS.md) · [Check it yourself](../c2-lite/verify/README.md)

## Is it for you?

| You have | Take |
|---|---|
| an RTX 30, 40 or 50 card, 32 GB of RAM, Windows, and want this model | this fork. Only an RTX 5060 was tried: a report from an RTX 30 or 40 is welcome |
| another card, another system or another model | [Strata](https://github.com/Niko1221/Strata) or [llama.cpp](https://github.com/ggml-org/llama.cpp) |

## Start

1. Download [the model file](https://huggingface.co/nivhypyr/Contour-C2-Lite-NemoChonk-Nano-95B-A7B-GGUF) (29.4 GB) and the zip of the [latest release](../../../releases).
2. Unpack the zip, open PowerShell in its folder, and give the path of the model file once:

```powershell
powershell -ExecutionPolicy Bypass -File c2-lite\setup.ps1 -Model D:\models\Contour-C2-Lite-95B-A7B-MTP.gguf
```

3. Start it, and stop it when you are done:

```powershell
powershell -ExecutionPolicy Bypass -File c2-lite\start.ps1
```

```powershell
powershell -ExecutionPolicy Bypass -File c2-lite\stop.ps1
```

The chat page is <http://127.0.0.1:8093>. For a coding tool, the address is `http://127.0.0.1:8093/v1` and the model `c2-lite`. Everything else is in [the instructions](../c2-lite/README.md).

## Before you download 29 GB

- It was run on **one PC**. Yours may behave differently. Good or bad, a report helps: `c2-lite\bench.py` prints a table to paste in an issue.
- The model takes almost all of the 32 GB of RAM. Close the browser and the games first.
- Text only, one request at a time.
- The code was written with Claude (Anthropic). Each kernel was compared with a reference, and read again by a model from another vendor.

## What is different from Strata 0.2.41

Neither of the two CUDA engines of Strata opens this file. This fork takes one of them, adds the four weight formats it did not know (IQ1_S, Q2_K, Q5_K, Q6_K), then the parts that make the model fast on a small card: kernels for this mix of formats, long reads in very large batches, experts shared between the card and the processor, drafts from the MTP block of the file, and a context of up to 262,144 tokens that only takes memory when it is used. The server got a few corrections for this model. [How it works](../c2-lite/HOW-IT-WORKS.md)

The work is on the branch `c2-lite`, on top of the tag `v0.2.41`. The README of Strata is [unchanged](../README.md).

## Thanks

- [Niko1221](https://github.com/Niko1221/Strata) and everyone who works on Strata. The engine, the server and the chat page are theirs. If this fork is useful to you, [support them](https://github.com/sponsors/Niko1221).
- gingertonik and LeandrosCatania ([#10480](https://github.com/Niko1221/Strata/issues/10480)) and brandostrong ([#10579](https://github.com/Niko1221/Strata/pull/10579)), who first showed that Strata's server can read long prompts in wide passes. The code here is another one, the idea is theirs.
- [nivhypyr](https://huggingface.co/nivhypyr) for Contour C2-Lite, and [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) for the model.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), the reference for every check. None of its code is in the engine path added here.

MIT licence, like Strata. The weights are not here and have their own licence.
