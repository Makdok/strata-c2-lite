# Mistral 5 Nano (NemoChonk 95B-A7B) on an RX 7900 XTX: faster prompt reading

This branch is [Strata](https://github.com/Niko1221/Strata) 0.2.43 with a new prompt-reading path for RDNA3 cards, on Linux and ROCm. It has never run on a real card yet.

**Everything is in [amd/README.md](../amd/README.md)**: build it, check it on your card, measure it, use it.

```sh
git clone --depth 1 -b rx7900xtx https://github.com/Makdok/strata-c2-lite strata-rx7900xtx
cd strata-rx7900xtx
amd/build.sh
amd/test.sh /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
```

For NVIDIA cards, see the branch [`c2-lite`](https://github.com/Makdok/strata-c2-lite/tree/c2-lite). Strata's own README is [unchanged](../README.md).
