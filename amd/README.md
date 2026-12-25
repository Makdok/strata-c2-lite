# NemoChonk-Nano-95B on an RX 7900 XTX: faster prompt reading

Strata 0.2.43's NemoChonk engine with a new prompt-reading path for RDNA3 (`gfx1100`), for the ISTA-DASLab GGUF files (`IQ1_S` to `IQ3_S`) and Strata's own packs.

**It has never run on a real card.** It was written without one: the compiled GPU code was checked instruction by instruction in an emulator, against Strata's kernels. The first real run is yours, so the kernels are checked on your card before anything else.

| | Strata 0.2.42, measured by rdna3-moe-tuning | expected here (simulated, 2,300 MHz) |
|---|---|---|
| read 4K / 32K, tok/s | 1,640 / 1,515 | 3,500 to 5,000 |
| write | 106 / 97 | about the same |

## 1. Build

Linux, ROCm 7.2, cmake 3.24 or newer, ninja. It downloads nothing and installs nothing.

```sh
git clone --depth 1 -b rx7900xtx https://github.com/Makdok/strata-c2-lite strata-rx7900xtx
cd strata-rx7900xtx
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

It takes the same options as Strata's `strata-nemochonk` and works with Strata's server (0.2.42 / 0.2.43). With rdna3-moe-tuning:

```sh
EXE=$PWD/build-amd/strata-nemochonk /path/to/engine/rdna3/nemochonk.sh serve
```

Then `rdna3/xbench.py` measures it like any other engine there: same server, same options.

`NCX_HOST_WRITE`, `NCX_GDP_IN6`, `NCX_X2_UNROLL`, `NCX_IQ_RA` and `NCX_XCHAIN` do not exist here, so writing is slower than with that repo's own build. To have both, apply this change to it (`nemochonk/` at 9ee77f5):

```sh
git apply -p2 --directory=nemochonk /path/to/strata-rx7900xtx/amd/for-rdna3-moe-tuning.patch
```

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
| `NCX_SERVE_SUPER=0` | reading in large batches in the server | yes |
| `NCX_R3_FLOW=0`, `NCX_R3_RELAY=0` | writing: expert requests without a stream wait, promotions copied by a helper thread | yes |

`NCX_PP_LM_MAX=65536` reads in batches of 65,536 tokens instead of 32,768: a little faster on very long prompts, but the stop button reacts later.

## What changed

- **Experts** (`ncx_r3_iq.cuh`): the 512 experts of a layer are unpacked once per large batch, not once per 4,096 tokens, then multiplied with the INT8 matrix instructions (WMMA). About 60 µs per token instead of 150 in simulation.
- **GDP recurrence** (`ncx_gdp_rdna3_seq.cuh`): one wave per SIMD, sums across a wave with DPP instead of LDS.
- **Sparse attention** (`ncx_r3_dsa.cuh`, `ncx_r3_mqa.cuh`) and **router** (`ncx_r3_gate.cuh`): WMMA.
- **Large batches in the server** (`ncx_serve.inc`): prompts go through each layer 32,768 tokens at a time, so experts that do not fit in VRAM cross PCIe once per batch, not once per 4,096 tokens.
- **`hiptest`** (`ncx_r3_test.inc`): the check of step 2.

License: MIT, like Strata. Based on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors. Not affiliated with Strata, AMD, Mistral or ISTA-DASLab.
