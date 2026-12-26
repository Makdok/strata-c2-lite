# Mistral 5 Nano 95B-A7B on an RX 7900 XTX

Strata 0.2.43's NemoChonk engine with new kernels for RDNA3 (`gfx1100`), for the ISTA-DASLab GGUF files (`IQ1_S` to `IQ3_S`) and Strata's own packs.

**Which file?** `IQ3_S`, 40 GB, the closest to the original model: [on the page of ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF). The card holds about half of it, the RAM the rest.

The reading part was written without a card and checked instruction by instruction in an emulator. [toreanjoel](https://github.com/toreanjoel) ran it on a real RX 7900 XTX, then [added the writing part](https://github.com/Makdok/antchonk/pull/2).

Measured by toreanjoel on 25 December 2026: 24 GB, 2,300 MHz, 294 W, ROCm 7.2.4, Ryzen 9 7945HX, 92 GB of RAM, `IQ3_S` with the DMTP5 drafter, no switches set, tokens per second.

| | with the reading part | with both |
|---|---:|---:|
| Read 4K / 32K (engine alone) | 2,952 / 3,683 | 3,017 / 3,683 |
| Read a 45K chat (server) | 3,495 | 3,497 |
| Write, short prompts, greedy / temperature 1 | 107 / 77 | 158 / 147 |
| Write in the 45K chat, greedy / temperature 1 | 87 / 73 | 109 / 116 |

In another run, against Strata's kernels in the same program: 1,639 → 3,162 to read 4K, 1,625 → 3,673 to read 32K. HumanEval with both parts: 157 and 160 of 164.

## 1. Build

Linux, ROCm 7.2, cmake 3.24 or newer, ninja. It downloads nothing and installs nothing.

```sh
git clone --depth 1 -b main https://github.com/Makdok/antchonk
cd antchonk
amd/build.sh
```

## 2. Check and measure

Stop the server first: the test needs the whole card.

```sh
amd/test.sh                                                             # kernels only, no model, 3 minutes
amd/test.sh /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf   # the same, then the speeds, 6 minutes more
```

It ends with a short report to paste. If the check says `ERROR`, stop there: the report names the kernel, and that alone is worth sending back.

## 3. Use it

The program takes the same options as Strata's `strata-nemochonk` and works with Strata's server (0.2.42 / 0.2.43). It keeps that file name because the server recognises the engine by it. With rdna3-moe-tuning:

```sh
EXE=$PWD/build-amd/strata-nemochonk /path/to/engine/rdna3/nemochonk.sh serve
```

Then `rdna3/xbench.py` measures it like any other engine there: same server, same options.

On a discrete RDNA3 card with 22 GB or more and a `.gguf` model, the writing switches (`r3_decode_defaults()` in `ncx_main.cu`) are set by themselves. A variable you set wins. With a processor of 16 threads or more, the experts that are not on the card are then computed by the processor while drafting: it rounds differently, so the wording of an answer can change from run to run.

## 4. Turn parts off

`NCX_R3=0` brings all of Strata's kernels back. One by one:

| Variable | Part | Same bits as Strata |
|---|---|---|
| `NCX_R3_IQ=0` | experts of the IQ files | yes, up to the order of one sum |
| `NCX_R3_EXPERTS=0`, `NCX_R3_GRID=0` | experts of Strata's packs | yes |
| `NCX_R3_DSA=0`, `NCX_R3_TOPK=0`, `NCX_R3_MQA=0` | sparse attention: scores, choice, attention | no, tiny rounding differences |
| `NCX_GDP_SCAN=2` | GDP recurrence | no, tiny rounding differences |
| `NCX_R3_GATE=0` | router | no, tiny rounding differences |
| `NCX_R3_ORDER=0` | mixer computed while experts are copied | yes |
| `NCX_R3_DECODE=0` | writing: all the switches set by themselves | no, see step 3 |
| `NCX_SERVE_SUPER=0` | reading in large batches in the server | yes |
| `NCX_R3_FLOW=0`, `NCX_R3_RELAY=0` | writing: expert requests without a stream wait, promotions copied by a helper thread | yes |

`NCX_PP_LM_MAX=65536` reads in batches of 65,536 tokens instead of 32,768: a little faster on very long prompts, but the stop button reacts later.

## What changed

This engine is in `engine/src/nemochonk/ncx_amd`, a copy of Strata's `ncx` with these changes. The `ncx` folder next to it is the one for NVIDIA cards.

- **Experts** (`ncx_r3_iq.cuh`): the 512 experts of a layer are unpacked once per large batch, not once per 4,096 tokens, then multiplied with the INT8 matrix instructions (WMMA). About 60 µs per token instead of 150 in simulation.
- **GDP recurrence** (`ncx_gdp_rdna3_seq.cuh`): one wave per SIMD, sums across a wave with DPP instead of LDS.
- **Sparse attention** (`ncx_r3_dsa.cuh`, `ncx_r3_mqa.cuh`) and **router** (`ncx_r3_gate.cuh`): WMMA.
- **Large batches in the server** (`ncx_serve.inc`): prompts go through each layer 32,768 tokens at a time, so experts that do not fit in VRAM cross PCIe once per batch, not once per 4,096 tokens.
- **Writing**, by toreanjoel: the six input projections of a GDP layer in one launch and weight rows read ahead (`ncx_hip_iq.cuh`), router results and expert table through host memory, gate + down projection and combine + norm merged (`ncx_main.cu`, `nc_kernels.cu`), the parallel top-k of Strata 0.2.44 (`ncx_topk_par.cuh`), and drafts at temperature 1.
- **`hiptest`** (`ncx_r3_test.inc`): the check of step 2.

License: MIT, like Strata. Based on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors. Not affiliated with Strata, AMD, Mistral or ISTA-DASLab.
