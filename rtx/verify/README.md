# Check it yourself

Is this engine as close to llama.cpp as llama.cpp is to itself? Three small programs answer that on your own PC. They also judge any later change of the engine.

## What is measured

Both engines read the same tokens. At each position, each of them gives a probability to every token that could come next. `compare.py` measures the distance between the two answers: the KL divergence, in nats, 0 when they are equal.

llama.cpp is not exact either. It rounds, and the rounding falls differently when the same text is read in batches of 1,024 tokens instead of 512. The probabilities move a little, and the most likely token changes at 1.5 to 3 % of the positions. This is its noise, and the yardstick:

**ratio** = distance between this engine and llama.cpp, divided by the distance between llama.cpp and itself

Comparing two generated answers would prove nothing. With this noise, two settings of llama.cpp write different texts after about 40 tokens on average (computed). Here the text is given, and nobody chooses a token.

## You need

- This fork, installed with `setup.ps1` ([instructions](../README.md)) and stopped with `stop.ps1`. Close the browser too: llama.cpp also takes nearly all of the RAM.
- llama.cpp [`b13665`](https://github.com/ggml-org/llama.cpp/releases/tag/b13665) for Windows: `llama-b13665-bin-win-cuda-13.5-x64.zip` and `cudart-llama-bin-win-cuda-13.5-x64.zip` (667 MB together), unpacked in the same folder. They need an NVIDIA driver 580 or newer. With an older one llama.cpp does not find the card, and `llama_logits.py` warns you: stop it and update the driver.
- About ten minutes.

## The check

Open PowerShell in the folder of the release, or of the repository. Write your folder of llama.cpp in the third line.

```powershell
$python = "rtx\.venv\Scripts\python.exe"
$model = (Get-Content rtx\data\local.json -Raw -Encoding UTF8 | ConvertFrom-Json).model
$llama = "D:\llama-b13665"
$work = "rtx\data\verify"
```

**1. Make the texts.** A second, no card.

```powershell
& $python rtx\verify\make_prompts.py $work\prompts.json
```

Three texts, of 2,000, 6,000 and 20,000 tokens, made from two source files of this repository. The user shows the first file and asks for the second one, and the model "answers" with it. Only this answer is judged, 9,500 tokens in all. The model never learned to predict what a user writes, and llama.cpp differs from itself 40 to 50 times more there.

The program prints the beginning of a SHA-256 for each text. They should be `760cb2a70185bcf9`, `f983321d1fd87058` and `f85cbbeca8acf10b`.

**2. llama.cpp reads them: the reference.** 3 minutes, 5 GiB of the card.

```powershell
& $python rtx\verify\llama_logits.py --llama $llama --model $model $work\prompts.json $work\reference
```

**3. llama.cpp reads them again in other batches: its noise.** 3 minutes, 5 GiB of the card.

```powershell
& $python rtx\verify\llama_logits.py --llama $llama --model $model $work\prompts.json $work\noise --batch 1024 --reference $work\reference
```

**4. This engine reads them, with the settings of the server.** A minute, nearly the whole card.

```powershell
$env:NCX_PROFILE = "$PWD\rtx\experts.profile"
(Get-Content rtx\config.json -Raw | ConvertFrom-Json).engine_env.PSObject.Properties | ForEach-Object { Set-Item "Env:$($_.Name)" $_.Value }
$engine = "rtx\engine\antchonk.exe"
$options = "--model", $model, "--ctx", "262144", "--kv", "bf16", "--tmax", "64", "--vram-reserve-mib", "1024"
& $engine golden @options --prompts $work\prompts.json --teacher-dir $work\reference --out $work\engine
```

The first two lines matter. `start.ps1` gives the engine `NCX_PROFILE` and the variables of `engine_env` in `config.json`: `NCX_CPU_ISA`, `NCX_RAM_KEEP_GIB`, `NCX_SCRATCH_MAX`, `NCX_PP_STAGE`, `NCX_PP_LM_MAX`, `NCX_PP_FRAC`, `NCX_PP_LM_FRAC`, `NCX_SPEC_SAMPLED` and `NCX_KV_MARGIN_MIB`. They decide how the reading is cut, which experts are on the card and which ones the processor computes. With other values, you check another engine than the one you use. Only the drafter is left out (`--spec 1 --dmtp5 gguf`): it proposes tokens, it does not compute these probabilities.

**5. It reads the longest one again, the way the server does.** A minute. In step 4 the engine reads one chunk of 4,096 tokens after the other. For a long prompt the server passes several chunks through each layer together, then writes one token at a time. `replay` does the same: here it reads 16,000 tokens at once, then takes the 4,000 of the answer one by one.

```powershell
& $engine replay @options --prompts $work\prompts.json --first-prompt 2 --ids 16000 --gen 4000 --teacher-dir $work\reference --out $work\server
```

**6. Compare.** A few seconds, no card.

```powershell
& $python rtx\verify\compare.py $work\reference $work\engine $work\server --noise $work\noise
```

## Read the result

There is one block for each step, 4 then 5. Its last lines look like this. Here, step 5 on a text of 250,000 tokens, on the test PC:

```
  against the noise of llama.cpp (rtx\data\verify\noise)
    model's turn, 2,001 positions: KL 4.83e-03, noise 4.77e-03; same first choice 96.70 %, noise 97.55 %
    99 % of the positions are below 5.50e-02, noise 4.76e-02; the largest KL is 1.35e-01, noise 3.91e-01
    ratio 1.01 (90 % interval 0.91 to 1.12): accepted, about as close to llama.cpp as llama.cpp is to itself
```

| Ratio | |
|---|---|
| 0.5 | an engine that never rounds: only the noise of llama.cpp is left |
| 1 | as noisy as llama.cpp |
| up to 1.5 | **accepted.** 1.5 is an engine twice as noisy as llama.cpp |
| 1.5 to 2.5 | to watch. Try again with more text |
| above 2.5 | probably a defect |

0.5 and 1.5 are computed, for errors that are independent. The 90 % interval says how well this amount of text pins the ratio down. The exit code is 1 when a ratio is above 1.5 or a file cannot be used, and 0 otherwise.

The ratio compares two means, and a mean can hide a few very bad positions. The line above the ratio is there for them: the largest KL of this engine should not be many times the one of the noise. In the results below it was 0.3 to 2.4 times as large. As a test, 12 rows out of 6,000 were replaced by a copy of the row before: the ratio was 1.17, still accepted, but the largest KL was 4 times the one of the noise. With one such row, nothing showed.

If one of the programs stopped early, the missing texts are named in the output, and the ratio is about the others only.

The first lines of the output give the details: each text, then the results by position in the text, then the places where the two engines do not have the same first choice, the clearest first. Look at the loss difference too. Above 0, this engine predicts the real text less well than llama.cpp. Between two settings of llama.cpp it was 0.003 at most on 789 positions, and 0.0005 on 21,124.

## Results on the test PC

RTX 5060 8 GB, Ryzen 7 5700X, 32 GB of DDR4-3200, Windows 11, 23 and 24 December 2026, with C2-Lite and version 0.2, whose third text had other source files in it. Version 0.3 gives the same bits with C2-Lite; its results with `IQ2_XXS` are in [HOW-IT-WORKS.md](../HOW-IT-WORKS.md#0-since-version-02).

| Text | Positions judged | Ratio (90 % interval) |
|---|---:|---:|
| **The three texts of step 1**, step 4 | 9,503 | 1.02 (0.98 to 1.06) |
| The longest of the three, step 5 | 4,001 | 1.20 (1.12 to 1.30) |
| 3 short conversations | 789 | 0.99 to 1.11, against four other batch settings |
| 6,000 tokens of code | 6,000 | 0.92 (0.84 to 1.01) |
| 20,000 tokens \* | 18,590 | 0.93 (0.89 to 0.97) |
| 60,000 tokens, step 5 | 2,001 | 1.05 (0.99 to 1.13) |
| 124,000 tokens, step 5 | 2,001 | 1.05 (0.98 to 1.14) |
| 250,000 tokens, step 5 | 2,001 | 1.01 (0.91 to 1.12) |

\* An earlier build of this engine. The 3 short conversations and the 6,000 tokens of code were read without the help of the processor, so that a run can be repeated to the bit, and so not with the settings of the server: `NCX_C2_ASSIST=0`, `NCX_PROMO_BUDGET=0`, `NCX_PP_STAGE=128`, `NCX_PP_LM_FRAC=0.7` and a context of 24,576. The rows of step 5 have the settings of the server. With the help of the processor on shorter texts, an earlier build had 1.00 (0.92 to 1.08) on 5 conversations of 900 to 1,200 tokens (2,534 positions), 1.02 (0.96 to 1.10) on 4 plain texts (5,300 positions) and 0.93 to 1.04 on the 3 short conversations. For the longest of the three texts, batches of 496 instead of 1,024 in step 3 gave 1.13 (1.07 to 1.21) in step 5.

One change of the engine came after these runs: how it counts the memory that other programs hold on the card. With the published engine, the 3 short conversations and the 6,000 tokens of code gave the same bits again, and the code that runs on the card is the same, function by function.

The texts of the other rows are not in the repository: some are private, some are other people's code. The KL values and more checks are in [HOW-IT-WORKS.md](../HOW-IT-WORKS.md#7-faithfulness).

## Does it notice a wrong engine?

This was tried with llama.cpp made wrong on purpose. With 9 experts per token instead of 10, the ratio is 3.0 on the three texts of step 1 (90 % interval 2.6 to 3.4). With 1,024 positions instead of 2,048 in the sparse attention, it is 2.6 on the longest of them (2.4 to 2.8) and 3.6 on another text of 20,000 tokens, but 1.0 on 6,000 tokens of plain code: not seen. So use long texts too. To try it:

```powershell
& $python rtx\verify\llama_logits.py --llama $llama --model $model $work\prompts.json $work\wrong --reference $work\reference --override nemochonk.expert_used_count=9
& $python rtx\verify\compare.py $work\reference $work\wrong --noise $work\noise
```

The other setting is `nemochonk.attention.indexer.top_k=1024`.

## Judge a change of the engine

Steps 1 to 3 are done once. Run steps 4 and 5 with the new engine and another `--out`, then compare them all at once: `compare.py $work\reference $work\engine $work\changed --noise $work\noise`.

There is a stricter test for a change that should not alter any number. Run step 4 before and after it with `$env:NCX_C2_ASSIST = "0"` and `$env:NCX_PROMO_BUDGET = "0"`: the `.bin` files must hold the same bytes (`fc.exe /b`). Without these two, what the processor computes depends on the moment, and two runs of the same engine can differ. Open a new window afterwards: they stay set in this one.

## Longer texts, and your own

`make_prompts.py $work\long.json --tokens 124000` makes one text of 124,000 tokens. Give `long.json` to steps 2 to 5, with `--first-prompt 0 --ids 120000` in step 5. The folders can stay the same: each file has the name of its text. Times on the test PC, loading included:

| Tokens | Step 2 | Step 3 | Step 4 |
|---:|---:|---:|---:|
| 60,000 | 4 min | 3 min | 1 min 15 s |
| 124,000 | 9 min | 7 min | 2 min 20 s |
| 250,000 | 18 min | 21 min, with `--batch 384` | 4 min 30 s |

At 250,000 tokens, batches of 512 left 150 MiB of the 8 GB free. Batches of 1,024 need more than that, so the noise was measured with 384. The 60,000 row had `--expert-cache-mib 600 --expert-cpu-share 0.6` in steps 2 and 3. On short texts, a cache of 900 MiB on the card gave the same bits in half the time and left 8 GiB of RAM free.

With your own files: `make_prompts.py $work\mine.json --tokens 8000 --files notes.txt spec.md --answer answer.txt`. The best thing to judge is a real answer of the model, with its reasoning between `[THINK]` and `[/THINK]` at the beginning of the file. A text needs more than 512 tokens. Up to that length, both runs of llama.cpp read it in one batch and compute the same thing: there is no noise to compare with.

## What it does not cover

- **What comes after the probabilities**: sampling, drafts, chat template, tool calls.
- **A defect smaller than the noise**, or one that llama.cpp has too. llama.cpp is the yardstick, not the truth.
- **Another build of llama.cpp.** Its DLL is called directly. `llama_logits.py` compares the layout of its structures with the one of `b13665` and refuses a DLL that differs. With `--check` it does only that, without the model or the card.
- **Another PC.** All of this ran on one.
