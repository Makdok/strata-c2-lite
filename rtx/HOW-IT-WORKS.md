# How it works

How a model file of 28 to 40 GB runs on an 8 GB card and 32 GB of RAM, or on a larger one, how the result was compared with llama.cpp, and what was not checked. The engine for AMD cards is another one: [amd/README.md](../amd/README.md). To install and use it: [README.md](README.md). To run the comparison yourself: [verify/README.md](verify/README.md).

**The catches first**

- The probabilities are as close to llama.cpp's as llama.cpp's are to its own with another batch size. They are not the same bits, and the same seed can give another text (section 4).
- After a long prompt, the comparison rests on one text per length, and on writing without drafts (section 7).
- When the model thinks for too long, the server closes the thinking so that an answer comes. That changes the text. It can be turned off (section 6).
- It takes nearly all of 32 GB of RAM, and answers one request at a time.
- This page is about the engine, not about what a small file lost against the full model: that is in [README.md](README.md#which-file).
- **Every number comes from one PC**, on 23 to 26 December 2026: RTX 5060 8 GB on PCIe 4.0 x8, Ryzen 7 5700X, 32 GB of DDR4-3200, Windows 11, CUDA 12.9. The only other one is the RTX 5070 of section 8, measured by a user.

**Sections 1 to 9 were written for version 0.2**: one file, C2-Lite, on top of Strata 0.2.41, called *upstream* there. Section 0 says what version 0.3 adds, and what Strata does now.

Strata 0.2.41 has two CUDA engines for this model family and neither opens C2-Lite: `strata-nemochonk` stops at an IQ4_XS weight, `ncx` at an IQ1_S one. This work is in `ncx`. It is installed as `antchonk.exe`, so that nobody takes it for an engine of Strata. The *trunk* is everything except the routed experts, the input embeddings and the MTP block. *Computed* means arithmetic on measured numbers. *Earlier build* means measured on the same days, before the last changes.

## 0. Since version 0.2

**Strata 0.2.43** is the new base. With C2-Lite, the engine of version 0.3 gives the same bits as version 0.2: three texts, 1,450 positions, read in one go, then one token at a time (with `NCX_C2_ASSIST=0` and `NCX_PROMO_BUDGET=0`, see section 4).

**The GSQ-RCO files of ISTA-DASLab.** Each matrix of these files has the format that suits it: seven formats for the experts, IQ1_S to IQ3_S, and up to ten for the rest of the model, down to IQ1_S and up to BF16. The kernels of sections 3 and 4 now have all of them, on the card and on the processor.

| `IQ2_XXS`, RTX 5060 8 GB | Read 4,096 tokens | Read 32,768 tokens | Write |
|---|---:|---:|---:|
| The kernels of Strata, in this program | 1,179 to 1,236 tok/s | 1,541 to 1,548 tok/s | 40 to 41 tok/s |
| This fork | 1,606 to 1,646 tok/s | 3,407 to 3,409 tok/s | 92 tok/s |

By [test.ps1](README.md#check-and-measure), two runs: a long text of source code is read, then the answer is written without drafts.

**Against Strata 0.2.44**, the last version when this was written, which has improved its own paths for these files: same file, same prompts, each program with its own server and the settings it chooses by itself on this PC.

| Through the server | Strata 0.2.44 | This fork |
|---|---:|---:|
| A short question, written | 30 to 31 tok/s | 103 to 104 tok/s |
| 18,300 tokens, first word after | 16.3 to 17.7 s | 5.4 to 6.2 s |
| then written | 32 to 33 tok/s | 100 tok/s |
| 57,800 tokens, first word after | 52.0 to 52.4 s | 16.7 s |
| then written | 33 tok/s | 96 tok/s |
| Eight answers, at temperatures 0 and 1, written | 29 to 41 tok/s, 32 on average | 98 to 142 tok/s, 112 on average |

From three starts of each program, four for this fork. The first long read after a start is the slowest: 6.2 s here for 18,300 tokens, then 5.4 to 5.7. Once, it took 12.9 s, not counted in the table. This did not come back in six more starts, and I do not know why. Strata was built here from its tag, with the same compiler. Its own packs of the model were not compared.

**Faithfulness**, by the method of section 7. The yardstick, llama.cpp against itself, was measured with `IQ2_XXS` and serves for both files:

| File | | Positions | KL, this engine | KL, llama.cpp against itself | Ratio | Same first choice, here and llama.cpp |
|---|---|---:|---:|---:|---:|---:|
| `IQ2_XXS` | reading, plain text | 11,300 | 0.0021 | 0.0022 | 1.0 | 98.3 %, 98.2 % |
| | reading, the model's turn | 3,323 | 0.0017 | 0.0017 | 1.0 | 98.6 %, 98.8 % |
| | reading, the model's turn, 20,000 tokens | 18,590 | 0.0015 | 0.0016 | 1.0 | 98.3 %, 98.3 % |
| | writing path, one token at a time, plain text | 5,300 | 0.0028 | 0.0025 | 1.1 | 97.6 %, 97.7 % |
| | writing path, one token at a time, the model's turn | 3,323 | 0.0021 | 0.0017 | 1.2 | 98.6 %, 98.8 % |
| | writing path, windows of 8 rows, the model's turn | 789 | 0.0026 | 0.0021 | 1.2 | 98.2 %, 98.2 % |
| `IQ2_S` | reading, plain text | 11,300 | 0.0020 | 0.0022 | 0.9 | 98.7 %, 98.2 % |
| | reading, the model's turn | 3,323 | 0.0018 | 0.0017 | 1.1 | 98.8 %, 98.8 % |
| | reading, the model's turn, 20,000 tokens | 18,590 | 0.0012 | 0.0016 | 0.8 | 98.5 %, 98.3 % |
| | writing path, one token at a time, plain text | 5,300 | 0.0022 | 0.0025 | 0.9 | 97.9 %, 97.7 % |
| | writing path, one token at a time, the model's turn | 3,323 | 0.0020 | 0.0017 | 1.2 | 98.7 %, 98.8 % |

The code for RTX 30 and the code for RTX 40 read the same texts with `IQ2_XXS`, on the RTX 5060 (section 7 says what that proves): 1.0 to 1.1 times the gap of llama.cpp with itself. Writing one token at a time, both give the same bits as the code for RTX 50 on 1,450 positions (with `NCX_C2_ASSIST=0` and `NCX_PROMO_BUDGET=0`).

**A larger file than the memory.** `IQ2_S` has 5 GB more experts than `IQ2_XXS`. On this PC, one in six stays on the SSD. It works because the use is so uneven: on the texts of `experts.profile`, the 10 % least used experts get 0.13 % of the requests, and the 20 % least used 1 %. Through the server, eight answers were written at 71 to 98 tok/s, 78 on average over two runs, where `IQ2_XXS` gives 98 to 142, 112 on average. 18,290 tokens are read in 5.4 to 6.1 s, instead of 5.4 to 6.2. `setup.ps1` does not choose it by itself on 8 GB: the margin is thin, and an open browser or a slow disk costs more than with `IQ2_XXS`.

**The drafter, from 11 GB of card up.** These files have no MTP block: the drafts come from Strata's own drafter, a file of 1.1 GB. On 8 GB it takes the place of 230 experts, and costs more than it brings. Through the server, eight answers were written at 103 tok/s with it and 112 without it (`IQ2_XXS`), 99.5 and 103.4 with C2-Lite. Words copied from the conversation are still proposed: this needs no memory. `"drafter": "on"` or `"off"` in `config.json` decides for you.

**The thinking of earlier turns stays in the prompt**, as in Strata, also when the client leaves it out. Version 0.2 took it out. [Unsloth measured what that costs](https://unsloth.ai/docs/models/mistral-5-nemochonk): on DeepSWE, long programming tasks, the same file went from 54.5 % to 72.2 % once its earlier thinking was kept.

**Several conversations.** When another conversation comes, the current one is kept in RAM, and comes back without being read again: 0.2 s to the first word instead of 8.5 s for 30,000 tokens here. A coding tool does this all the time, with its titles and its sub-agents. The code is Strata's, where it is an option. The changes: four checkpoints are kept with a conversation instead of twelve, and no RAM left means that it is not kept, not that the engine stops. `config.json` gives the size.

**Tokens drawn in one wait.** With a temperature, all the rows of a window are filtered on the card at once and come back together, an idea taken from Strata 0.2.44. The choice is the same: with `NCX_ROW_SAMPLE=2`, which draws each token both ways, 5,500 tokens written at temperature 1 were all the same.

**A faster start.** Several threads read the file in its own order, the trunk included, instead of one page fault after another and the experts in their order of use. From `start.ps1` to the first possible request, with a file that Windows does not have in memory: 19.5 s instead of 23.8 (one run each, `IQ2_XXS`).

**Pictures, without a place for the reader.** Strata's picture reader works here too, a file of 1.7 GB. Strata keeps it on the card from 24 GB up, and lets the processor read the pictures below: 1.7 GB of RAM, and 1 min 45 here for a picture of 1540 x 1155. Here it stays on the disk, and its weights go through the card while a picture is read. They are used in 32 stages: the patches, 30 layers, the projector. Two places on the card take them in turn, one is used while the next stage arrives in the other. Four threads read the file ahead, into 96 MiB of RAM. Between two pictures nothing stays on the card, so a card runs the same model file with or without pictures.

| RTX 5060, `IQ2_XXS`, through the server | To read the picture | With a short answer |
|---|---:|---:|
| 644 x 504 | 0.8 to 2.1 s | 2.3 to 4.2 s |
| screenshot, 1288 x 728 | 2.9 s | 5.9 to 6.3 s |
| 1540 x 1176 | 8.5 s | 11.6 s |
| 1540 x 1540, the largest | 13.1 s | |

With the reader always on the card, the same pictures take 0.03 to 0.15 s less. The first one after a start takes up to 0.3 s more. What comes out is the same, bit for bit (four sizes, from 336 x 336 to 1540 x 1540).

The computation needs memory too. Strata's reader takes up to 2.5 GiB for it, besides its weights. Here both together take 0.5 GiB for a screenshot and 0.8 at most: the buffers share their places, and the attention is computed some rows at a time. When that is not free, the least used experts leave the card for the time of the picture.

**Not tested.** Of the five files, `IQ2_XXS` and `IQ2_S` were run. The others use the same formats in other proportions, and the largest two need more RAM than this PC has.

## 1. The problem in numbers

The file holds 24.8 GB of routed experts (28 layers of 512, 1.73 MB each on average), 3.46 GB of trunk and embeddings, and 1.13 GB for the MTP block, which makes the drafts. With Windows running, 25 GiB of RAM were free. CUDA gave 7,032 of the 8,124 MiB of the card as free, the same at every start: this is what Windows lets one program use, not what the others leave.

One token needs 2.80 GB of trunk and 0.485 GB of experts, ten in each of the 28 layers. Time to read them once (computed):

| From | Speed | Trunk | 280 experts |
|---|---:|---:|---:|
| the card | 429 GB/s | 6.5 ms | 1.1 ms |
| RAM | 39.5 GB/s | 71 ms | 12 ms |
| RAM, through PCIe | 14.2 GB/s | 197 ms | 34 ms |
| the SSD | 3.8 GB/s | 739 ms | 128 ms |

So the trunk has to stay on the card. About one expert in eight fits beside it. The others have to be in RAM, and copying them to the card for each token is too slow.

## 2. Where things live

After the start, with a context of 262,144 tokens:

| Place | Content | Size |
|---|---|---:|
| Card | trunk, in the formats of the file | 2,785 MiB |
| Card | 1,707 experts, each in a slot of its exact size, and 16 transit slots | 2.75 GiB |
| Card | attention cache, 10,240 bytes per token (BF16). It takes memory as the conversation grows | 0 to 2.5 GiB |
| Card | drafter | 250 MiB |
| RAM, locked | experts, ready for the card to copy. Windows refused to lock more than 15.0 GiB | 14.8 GiB |
| RAM, pages of the model file | more experts | 5.5 GiB |
| SSD | the experts that fit nowhere else (computed) | about 0.1 GiB |

**Other programs on the card.** Windows tells the engine what it may use, and that figure stays the same when a browser holds a part of the card. An earlier build believed it. With 1.3 GiB held by a browser, Windows then moved memory between the card and the RAM all the time, and a prompt of 113,000 tokens was only at 20,480 after 173 s. Now the engine also asks NVML, the library behind `nvidia-smi`, at the start and each time the context grows. It takes fewer expert slots, and gives them up in time. Strata's main engine has the same thing as an option, `STRATA_VRAM_FREE=device`. Measured with [bench.py](bench.py) while a browser page made for this test held a part of the card. The first row is section 8. The others are one to three runs each, with the last three builds:

| Held by the browser | Short question, written | 18,000 tokens, first word after | 113,000 tokens | 238,000 tokens |
|---:|---:|---:|---:|---:|
| 0 | 87.4 to 97.5 tok/s | 5.3 to 5.8 s | 33.0 s | 80.4 s |
| 700 MiB | 85.4 tok/s | 5.7 s | 34.1 s | 81.9 s |
| 1,300 MiB | 80.1 to 83.2 tok/s | 5.8 to 5.9 s | 38.1 s | 101 s |
| 2,000 MiB | 71.3 tok/s | 6.4 s | 42.6 s | not measured |

**Which experts are on the card**

- At the start, the most used ones in `experts.profile`: how often each expert was used on 14 of the texts of section 7 (18,173 tokens). The pull requests are not among them. It is only a starting point, worth 1 to 2 points of hits at the beginning of a conversation and nothing later (computed on recorded choices).
- Then the conversation decides. Each expert has two rates of use, one that forgets half every 64 tokens and one every 600. Its score is the first plus half of the second. Tokens that are read count like tokens that are written.
- After a read, each slot takes the best expert of its size, if it scores 1.15 times more than the one that is there.
- While the model writes, up to 8 experts per token are exchanged in the background, always for one of the same size. The card's table changes only between two tokens.

A GGUF says nothing about which experts are used. Upstream then fills the card with whole layers. In a test with 1,603 slots, 95 % of them could only hold experts of 4 of the 28 layers (computed), and 20 % of the experts asked for were on the card. On the same text it was 68 % with 1,625 slots given to one expert of each layer in turn, and 73 % with the rules above and 2,045 slots (earlier builds).

The share is lower just after a long read, and the context takes slots away as it grows. Here with earlier builds and without the drafter, whose memory is worth about 170 slots:

| Tokens read | Experts found on the card, first 256 tokens written | First 1,999 |
|---:|---:|---:|
| 58,000 | 57.5 % | 66.4 % |
| 122,000 | 52.5 % | 63.2 % |
| 248,000 | 37.4 % | 49.4 % |

## 3. Reading a prompt

**Each missing expert is sent once per pass.** The prompt is cut into chunks of 4,096 tokens, and one chunk asks for about three experts in four. A pass sends every expert that is not on the card, without waiting to know which ones are asked for. With one chunk per pass, 16,000 tokens sent 85.9 GiB through PCIe. So several chunks go through the model together, one layer at a time: in each layer they all use the experts that are on the card, then the missing ones come up in groups, once each. The same 16,000 tokens sent 21.6 GiB (earlier builds). A pass holds up to 32,768 tokens, less when the context leaves less room. Upstream had this path, but its server did not use it: it does since 0.2.44. The idea of using it there comes from [#10480](https://github.com/Niko1221/Strata/issues/10480) and [#10579](https://github.com/Niko1221/Strata/pull/10579). The code here is another one.

**New kernels for the formats of this file**

| Part | What changed |
|---|---|
| Experts (IQ1_S, IQ2_XXS, IQ2_XS, IQ3_XXS) | 1.7 to 1.8 times faster on 4,096 tokens, same bits as the kernels they replace |
| Trunk (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS) | 0.1 % from the exact sums, against 0.25 % for upstream's path and 1 % for int8, which is what llama.cpp does |
| Recurrence, 32 layers | one launch per layer and no working memory. The state is more than 10 times closer to a computation in double precision than with upstream's TF32 path. Upstream's default path, in BF16, was not compared |

- **Sparse attention, with the exact choice.** In 8 layers, past 2,048 tokens, a token reads only the 2,048 positions with the best scores. Past 4,096 tokens, each token first scores one position in 16 to 128, fewer as the context grows. This gives a threshold that 1.3 to 2.3 times 2,048 positions should pass (computed). Then all the scores are computed, only those above the threshold are kept, and the 2,048 best are taken among them. When too few or too many pass, the token is done again in full. The sample saves time and never changes the result.
- **The 2-second limit of Windows.** Windows resets a card that spends more than 2 seconds in one launch. The worst case here is a chunk of 4,096 tokens that all have to be done again at 262,144 tokens of context: 3.4 s. It is cut into eight launches of 0.42 s.
- **Long prompts by parts.** The context takes its memory from the slots of the experts. Taken at once for a very long prompt, it would only leave room for short passes. So the prompt is read in parts and the context grows in between. A prompt of 235,078 tokens took three: 163,840 tokens in 10 passes with 1,112 expert slots left, 32,768 in 2 passes with 917, and 38,470 in 4 passes with 671. The next short conversation had its 1,707 slots back.
- **Short reads**, up to 4,096 tokens, are held back by PCIe: 2,000 tokens ask for about 70 % of all the experts, and many of these serve only a few tokens. The processor computes the missing ones that are asked for least, by 8 tokens at most, while the link brings the others. On 2,000 tokens it took 115 of the 301 missing ones per layer, and the read lasted 0.86 s instead of 1.19 (earlier build).
- **Checkpoints.** The state of a recurrent layer cannot be rewound. The engine keeps up to 12 copies of these states, 28.4 MB each, taken during a read, at its end and at the end of a reply. A new question starts from the last copy that still fits the conversation.

## 4. Writing

- **One token is 29 CUDA graphs**, recorded once and replayed: 710 kernels, or 758 past 2,048 tokens of context. Before, it was 1,176 launches. A launch costs about 8 us alone and 0.4 us inside a graph. A graph ends where the processor has to know which ten experts a layer has chosen. New kernels took the trunk products from 12.6 to 7.1 ms per token. They read the card's memory at 394 GB/s, where a plain read reaches 429.
- **Missing experts are computed by the processor, not copied.** With half of the 280 experts missing, copying them would take 17 ms per token. The processor needs 8 to 9 ms (both computed, from 14.2 GB/s and from 57 to 64 us per expert with 8 threads), and works while the card runs its own experts. Upstream has this scheme; the AVX2 kernels are new.
- **Rounding.** While writing, activations are rounded to 8 bits before each product, per 32 values on the card and per 256 on the processor. llama.cpp's CUDA and CPU back ends do the same.
- **Drafts.** Upstream's drafter runs a reduced form of the MTP block, with 64 of its 512 experts, and also proposes text already seen in the conversation. Reading this block from a GGUF is new. The model checks 1 to 7 proposed tokens in one window of 2 to 8 rows. At each row it draws its own token, with the same sampler and the same random numbers as without drafts, and the first proposed token that differs ends the window. So a draft can save time but cannot change the probabilities, at temperature 1 too, apart from the rounding of a window (the row about windows in section 7). This check is upstream's. For requests with a temperature it was off by default there, and on here: since 0.2.44, Strata has it on from 11 GB of card up. The gain was 9 to 10 % on 13 prompts of 120 to 3,600 tokens and 2 % after 248,000 tokens (earlier builds). In the runs of section 8, 62 % of the drafter's tokens were accepted. Since version 0.3, a card of less than 11 GB does not load the drafter any more: section 0 says why.
- **Not reproducible to the bit.** The card and the processor do not round in the same way, and which of them computes an expert depends on what is on the card at that moment. On the same 13 prompts, two runs with the same seed, without drafts, wrote up to 60 tokens and had the first 0 to 32 in common, 8 on average. With `NCX_C2_ASSIST=0`, `NCX_PROMO_BUDGET=0` and no drafts, 6 prompts out of 6 gave the same 60 tokens twice.

## 5. Memory guard

Once loaded, 2.5 to 3.6 GiB of RAM were free, and 1.3 GiB at the lowest in a conversation of 240,000 tokens. When Windows runs short, it refuses the memory the graphics driver needs to run a command. A refused launch says nothing: the numbers of the step before stay in place, and the text would go wrong in silence. So:

- **A thread looks at the free RAM every 10 ms.** Below 1.25 GiB it gives pages of the model file back to Windows, starting with the least used experts of `experts.profile`, until 2 GiB are free. These experts are read from the SSD when they are needed again: slower, same result. It acted twice while reading 235,000 tokens, for 0.8 GiB each time. The 14.8 GiB that are locked stay.
- **The engine looks for a refused launch each time it takes a result from the card.** If there is one, it writes the error in its log and stops. The server starts it again at the next request.

## 6. Server

This is Strata's server. The changes apply to this model family only. *Before* is Strata 0.2.41. Because of the first row, the other rows about tools were seen there with the chat template of its own packs.

| Case | Before | Now |
|---|---|---|
| Request with tools, chat template of this file | error 500 | works: the tools are given in the form this template reads |
| System message after the first turn | joined to the next user message | left where it is: the template takes it |
| Thinking of earlier turns, when the client leaves it out | put back | put back again since version 0.3 (section 0). Version 0.2 left it out |
| Tool results, when some are missing | in the order received | in the order of the calls |
| The answer quotes `[THINK]`, `[/THINK]` or a whole call in ordinary letters | taken for the real tags | text: the real tags are control tokens |
| `<tool_call>` or `<invoke>` quoted in an answer | run | text: only `[TOOL_CALLS]` makes a call |
| Tool call with damaged JSON | its text was lost; in a stream, part of the call had been sent | repaired if it can only mean one thing. If not, it is not run: it comes back as text, with `strata_unread_tool_markup` in the reply |
| Call to a tool that was not declared | rewritten | returned as the model wrote it |
| No seed in the request | always seed 42, so a second try failed like the first | drawn at random and written in the log |
| `/v1/completions` | no `<s>` | `<s>` added |
| Room kept for the answer | from `max_tokens` 1,024 on | from 16 on |

- **Same prompt as llama.cpp**: the same tokens on 1,500 random conversations, and on 173 of the 188 odd cases, written by hand, that llama.cpp accepts. Among the 15 others: very large whole numbers, call arguments that are not an object, a forced tool, thinking turned off, and a tag typed in a message.
- **Tags in a message or a file**, like `</s>` or `[TOOL_CALLS]`, stay text, as in upstream. llama-server reads them as the real ones. The prompts of `bench.py` quote 15 or 16 of them, so they count 44 or 46 tokens more here than there. Everything else in them is cut into the same tokens.
- **Tool calls**: a whole call of a declared tool also runs when the model writes it inside its thinking. In a stream, a call is sent once it is whole, where upstream sends its arguments as they are written. Damaged calls were only tested with a mock engine: the real model has not written one yet. Some damage is valid JSON and is not seen: with a single backslash, `"C:\new"` reaches the tool with a line end in it.
- **Tests** (version 0.2): Strata's server tests and 43 new ones, 3,681 in all, 95 of them skipped. 3 fail, and the same 3 fail without these changes. Version 0.3, on Strata 0.2.43: 3,663 in all, 96 skipped. 68 fail on this PC, in 14 files, and as many in the same files without these changes: for 64 of them, Windows does not delete a file that is still open. Four of Strata's tests for this model family were replaced or expect something else, because the behaviour changed on purpose: a stray closing tag, text after `[ARGS]` that is not JSON, a call inside the thinking, the drawn seed. On the other families, 45,528 random requests with a mock engine got the same answers as from Strata's own server.

**64,000 tokens, and room for the answer.** This model can think for a very long time. A request that sets no limit gets 64,000 tokens, or what is left of the context, thinking included. If the thinking does not end, the server first writes a sentence in it ("I have about N tokens of thinking left..."), then closes it ("I have thought about this long enough; time to give my answer."), and the model answers. With a mock engine that never stops thinking, a limit of 64,000 tokens gave the warning after 45,968, the closing after 48,303 and 15,681 tokens for the answer; a limit of 4,000 gave 2,556, 3,010 and 974. In the last run with the real model, 4 replies out of 15 were closed this way: their limits were 6,000 to 9,000 tokens. **This changes what the model would have written.** In `config.json`, `"answer_room": false` turns it off, and `"reasoning_soft_landing": false` removes the warning only. Both are features of Strata. Here, room is also kept for limits from 16 to 1,023 tokens, and when a call begun inside the thinking never ends.

## 7. Faithfulness

**The question**: with the same file, does this engine give the next token the same probabilities as llama.cpp `b13665`?

1. Both engines read the same token ids. Nobody chooses a token.
2. At each position, the two sets of probabilities are compared by their KL divergence, in nats, over the 64 best tokens of both sides and the rest of the vocabulary as one more entry. This finds 88 to 96 % of the exact value.
3. llama.cpp is compared with itself in the same way, after changing only its batch size: 512 tokens for the reference, then 64, 384, 496, 1,024 or one at a time. This is the yardstick: same program, same weights, other roundings.
4. The result is the ratio of the two. 1 means as close to llama.cpp as llama.cpp is to itself. If the errors are independent, an exact engine gives 0.5 and an engine twice as noisy gives 1.5. Up to 1.5 is accepted, above 2.5 is probably a defect.

- **Why llama.cpp differs from itself.** It rounds the activations to 8 bits before each product, so a tiny difference changes some roundings, then grows. With batches of 64 instead of 512, the state of the trunk differs by 0.0004 % after the first layer and by 11 % after layer 18.
- **Only the model's own turn is judged**, from the end of the question to the end of the reply. On the user's text, which the model never learned to predict, llama.cpp differs from itself 40 to 50 times more. Plain text without a conversation, like the 6,000 tokens of code, is judged whole.
- **Why not compare generated texts.** The first choice changes at 2.1 to 2.8 % of the positions when llama.cpp changes its batch size. Two such texts part after 36 to 49 tokens on average (computed), so a different text proves nothing.

**What the method can see**: llama.cpp with one setting made wrong on purpose.

| Wrong setting | Text | Ratio | |
|---|---|---:|---|
| 9 experts per token instead of 10 | 4 short texts | 2.6 to 3.3 | seen |
| 256 attention positions instead of 2,048 | 6,000 tokens of code | 4.4 | seen |
| 1,024 attention positions instead of 2,048 | 20,000 tokens, mostly a reasoning | 3.6 | seen |
| 1,024 attention positions instead of 2,048 | 6,000 tokens of code | 1.0 | **not seen** |

A defect smaller than the noise stays invisible, and plain code says little about the sparse attention.

**Results.** The rows marked * come from earlier builds. On the first two texts, the builds tested from the one of the 60,000 row to the one made from this repository all gave the same bits. The three longest texts are pull requests followed by 2,000 tokens that this engine wrote, then given to both. The texts are not in this repository: [verify](verify/README.md) makes others.

| Text | Positions | KL, this engine | KL, llama.cpp against itself | Ratio (90 % interval) | Same first choice, here and llama.cpp |
|---|---:|---:|---:|---:|---:|
| 3 short conversations | 789 | 0.00350 | 0.00316 to 0.00354 | 0.99 to 1.11 | 98.2 %, 97.2 to 97.9 % |
| 6,000 tokens of code | 6,000 | 0.00251 | 0.00273 | 0.92 (0.84 to 1.01) | 98.5 %, 98.3 % |
| 5 conversations of 900 to 1,200 tokens, read with the help of the processor * | 2,534 | 0.00195 | 0.00195 | 1.00 (0.92 to 1.08) | 98.5 %, 98.5 % |
| 4 plain texts of 1,200 to 1,500 tokens, read in the same way * | 5,300 | 0.00255 | 0.00249 | 1.02 (0.96 to 1.10) | 97.7 %, 97.8 % |
| 20,000 tokens * | 18,590 | 0.00398 | 0.00428 | 0.93 (0.89 to 0.97) | 98.0 %, 97.9 % |
| 60,000 tokens * | 2,001 | 0.00379 | 0.00410 | 0.93 (0.85 to 1.03) | 98.6 %, 98.2 % |
| 124,000 tokens * | 2,001 | 0.00631 | 0.00596 | 1.06 (0.98 to 1.18) | 97.2 %, 97.4 % |
| 250,000 tokens * | 2,001 | 0.00460 | 0.00477 | 0.96 (0.87 to 1.07) | 97.4 %, 97.6 % |
| The 3 short ones through the writing path, one token at a time * | 789 | 0.00359 | 0.00316 to 0.00354 | 1.01 to 1.13 | 98.2 %, 97.2 to 97.9 % |
| The same in windows of 2, 4 and 8 rows * | 789 | 0.00345 to 0.00385 | 0.00316 to 0.00354 | 0.98 to 1.22 | 97.3 to 98.7 %, 97.2 to 97.9 % |

**How they were run.** The first two and the last two rows had no help from the processor in reads and no exchanges of experts (`NCX_C2_ASSIST=0`, `NCX_PROMO_BUDGET=0`), so that a run could be repeated to the bit. The server has both on, and so had the rows of 900 to 1,500, 124,000 and 250,000 tokens. With both on, the 3 short conversations gave 0.93 to 1.04 (earlier build). The 20,000 and 60,000 tokens may have been read without the help: what these builds did by default was not noted.

**The path of the server.** The runs above read one chunk after the other. The server reads several chunks together (section 3), adds up the ten experts of a token in another order, then writes one token at a time. So the three longest texts were read again in the passes of the server, with its settings, up to the last 2,000 tokens. These went one by one through the kernels that write, without drafts. The first row is the longest text of the [kit](verify/README.md), made of source files of this repository, with its last 4,000 tokens:

| Tokens read | KL, this engine | KL, llama.cpp against itself | Ratio (90 % interval) | Same first choice, here and llama.cpp | Mean loss, here and llama.cpp with two batch sizes |
|---:|---:|---:|---:|---:|---:|
| 16,000 | 0.00344 | 0.00286 and 0.00303, with two batch sizes | 1.20 (1.12 to 1.30) and 1.13 (1.07 to 1.21) | 97.9 %, 98.2 and 97.8 % | 1.3834, 1.3845 and 1.3837 |
| 58,000 | 0.00432 | 0.00410 | 1.05 (0.99 to 1.13) | 98.8 %, 98.2 % | 0.5504, 0.5531 and 0.5530 |
| 122,000 | 0.00626 | 0.00596 | 1.05 (0.98 to 1.14) | 96.9 %, 97.4 % | 0.6478, 0.6440 and 0.6458 |
| 248,000 | 0.00483 | 0.00477 | 1.01 (0.91 to 1.12) | 96.7 %, 97.6 % | 0.5439, 0.5451 and 0.5455 |

The other rows are 2,001 positions each. One change came after these runs: how the engine counts the memory that other programs hold (section 2). The code that runs on the card stayed the same, function by function. The mean loss says how well the text itself was predicted: lower is better. One chunk after the other, the three texts of the kit gave 1.02 (0.98 to 1.06) on 9,503 positions.

**The code for RTX 30 and 40.** On 25 December, two engines built for those cards only (`-Arch 86` and `-Arch 89`) ran on the RTX 5060: its driver compiles their intermediate code again for the card it finds. On the 14 texts, 38,173 positions, then on 2,001 positions after 58,000 tokens, the ratios went from 0.9 to 1.1, for RTX 30 as for RTX 40. This checks the kernels. It says nothing about the speed on those cards, nor about the code NVIDIA's compiler makes for them.

**The kernels one by one**, on real weights of the file:

| Kernels | Compared with | Result |
|---|---|---|
| Experts on the processor | ggml's AVX2 kernels | same bits, 30 million numbers with 8 threads |
| Experts on the card, reading | the kernels they replace | same bits, 272 checks |
| Choice of the 2,048 positions | upstream's kernel, and sums in double precision | 440 checks up to 262,144 tokens, 0 wrong. Past 65,536 tokens the keys are real ones, repeated, scaled or shuffled |
| Recurrence, 2 of the 32 layers, 8,192 tokens | sums in double precision | state within 0.003 %, 0.013 % for the worst head |
| Writing loop | the loop it replaces | same bits, 7,450 positions |

## 8. Speed

**The same prompts to both servers**, with [bench.py](bench.py): source files of this repository and a question about them, temperature 0. Nothing is kept from one run to the next.

| Prompt | Server | Runs | First word after | Read | Written |
|---|---|---:|---:|---:|---:|
| A short question | llama.cpp `b13665` | 4 | 0.4 to 1.1 s | | 30.7 to 39.3 tok/s |
| | this fork | 4 | 0.2 to 0.3 s | | 87.4 to 97.5 tok/s |
| 18,000 tokens | llama.cpp | 4 | 20.8 to 35.2 s | 518 to 877 tok/s | 33.6 to 38.0 tok/s |
| | this fork | 3 | 5.3 to 5.8 s | 3,165 to 3,480 tok/s | 79.8 to 94.1 tok/s |
| 58,000 tokens | llama.cpp | 1 | 73.0 s | 790 tok/s | 34.8 tok/s |
| | this fork | 3 | 16.0 to 16.3 s | 3,538 to 3,601 tok/s | 78.1 to 87.7 tok/s |
| 113,000 tokens | this fork | 1 | 33.0 s | 3,442 tok/s | 84.7 tok/s |
| 238,000 tokens | this fork | 1 | 80.4 s | 2,956 tok/s | 66.3 tok/s |

**On an RTX 5070 12 GB**, with a Ryzen 7 7700, 32 GB of RAM and PCIe at 28.4 GB/s, version 0.2, C2-Lite, the same program, [measured by a user](https://github.com/Makdok/antchonk/issues/1): 18,293 tokens read at 4,555 tok/s, first word after 4.0 s, then 129 tok/s written; 57,723 tokens read at 5,147 tok/s, first word after 11.2 s, then 120 tok/s; a short question, 125 tok/s.

The first word is the first word of the thinking. Read is the length of the prompt divided by the time to that word. For both servers, the first long read after the start is the slowest. llama.cpp was not timed here on prompts longer than 58,000 tokens.

llama.cpp ran with `-c 32768 -ngl 99 -fa on -np 1 -cmoe -b 4096 -ub 4096 -t 8 --moe-cache-mib 900 --moe-cache-cpu-share 0.6`. This was the best compromise of ten settings tried here (batch 2,048 to 6,144, cache 128 to 1,800 MiB, processor's share 0.4 to 1, automatic). One of its four runs and the prompt of 58,000 tokens had a longer context and a smaller cache: `-c 65536 --moe-cache-mib 600`. On other prompts, batches of 6,144 read at up to 945 tok/s but it wrote at 26 to 30. With the experts of the last layers on the card (`-ncmoe 36`, batches of 2,048) it read at 280 to 374 and wrote at 27 to 28. With its MTP drafts (`--spec-type draft-mtp --spec-draft-n-max 3 -cmoed`) it read the 18,000 tokens at 189 to 219 tok/s and wrote at 26 to 31. The author of the GGUF also measured it faster without them. Someone who knows llama.cpp better may find something faster: please say so in an issue.

**Real requests to this fork**, temperature 1, one run each. Three pull requests, each followed by a second question:

| Pull request | First word after | Read | Written | Next question: first word after | Written |
|---:|---:|---:|---:|---:|---:|
| 58,185 tokens | 16.5 s | 3,530 tok/s | 93 tok/s | 0.9 s | 101 tok/s |
| 115,430 tokens | 34.4 s | 3,360 tok/s | 91 tok/s | 1.0 s | 90 tok/s |
| 235,078 tokens | 78.6 s | 2,990 tok/s | 72 tok/s | 1.1 s | 74 tok/s |

**The recorded task** of the front page is one request to both servers: Python's `statistics.py` with one line changed, 17,651 tokens, temperature 0, low effort. Over three runs llama.cpp gave its first word after 20.4 to 24.4 s and wrote at 35.5 to 37.4 tok/s. This fork: 5.1 s, and 91.2 to 97.7 tok/s.

**What Strata already did.** Upstream's `ncx` with only the four missing formats (IQ1_S, Q2_K, Q5_K, Q6_K) was already faithful: ratio 0.95 on 21,124 positions. This is what the rest adds, on the same recorded text, without drafts. In the rows marked *, the left column already had one more fix, for RAM that was taken twice; even so, about 55 experts per token still came from the SSD. The right column also read the probabilities back while writing, which costs about 1 ms per token.

| | `ncx` with the four formats | This fork, earlier build |
|---|---:|---:|
| Read 20,000 tokens, all the probabilities returned | 54.0 s | 23.3 s |
| Read 1,500 tokens * | 308 tok/s | 714 tok/s |
| Then write 768 tokens * | 20.9 tok/s | 82.9 tok/s |
| Experts found on the card meanwhile * | 20 % | 73 % |

**What limits it now**

- Writing: the card alone needs about 11 ms per token, timers included, 7.1 of them for the trunk (earlier build). Without drafts, the median token of the last build took 10.7 ms after 18,000 tokens, 11.7 to 11.8 ms after 58,000 and 12.1 to 12.2 ms after 122,000, over the first 100 to 300 tokens. After 248,000 tokens an earlier build took 15.0 ms, over 1,999 tokens and with the probabilities read back each time, which adds about 1 ms.
- Reading: the work of the card when a pass holds five chunks or more, the copies of the experts when it holds fewer (computed).

[bench.py](bench.py) measures your PC.

## 9. Switches

For one start: `start.ps1 -Set NAME=VALUE,NAME=VALUE`. For good: `engine_env` in [config.json](config.json). 0 turns an on/off switch off. That is a lot of switches: most are there so that each new part can be compared with the one it replaces.

| Added here | Default | What it does |
|---|---|---|
| `NCX_C2_STEP` | on | 0: one launch per kernel, and all that `NCX_C2_CACHE=0` does |
| `NCX_C2_XW`, `NCX_C2_TRUNK`, `NCX_C2_TRUNK_SMALL`, `NCX_C2_CPU` | on | writing kernels: experts, trunk, small trunk matrices kept compressed, experts on the processor |
| `NCX_C2_CACHE` | on | choice of the experts on the card from the conversation. 0: upstream's rule for the exchanges, and no `NCX_C2_ASSIST`, `NCX_PP_SMALL`, `NCX_PP_PART` or `NCX_SERVE_WARM`. `NCX_PROMO_BUDGET=0` does the same, without any exchange |
| `NCX_C2_HALF`, `NCX_C2_W2`, `NCX_C2_REFILL`, `NCX_C2_BUDGET` | 64,600 / 0.5 / 1.15 / 8 | its two half-lives, the weight of the slow rate, the score ratio to take a slot after a read, the experts exchanged per written token at most |
| `NCX_C2_XPP`, `NCX_C2_GDP`, `NCX_C2_ONE_SORT` | on | reading kernels: experts, recurrence, one sort per layer |
| `NCX_C2_TPP` | 2 | reading, trunk: 2 FP16, 1 int8, 0 upstream's BF16 path |
| `NCX_C2_DPP` | on | reading, sparse attention and residual streams. Off below compute capability 8.0 |
| `NCX_C2_ASSIST`, `NCX_C2_ASSIST_T`, `NCX_C2_ASSIST_R` | on / 4096 / 0.45 | the processor helps with short reads, up to this length. The last one is the first guess of its cost against PCIe, then measured; negative keeps it fixed |
| `NCX_PP_SLIM`, `NCX_PP_SMALL` | on | less working memory per token read. Chunks of 2,048 to 512, and fewer transit slots, when room is short |
| `NCX_PP_PART` | 32768 | length of the parts of a very long prompt, after the first one. 0: never cut |
| `NCX_KV_MARGIN_MIB` | 128, shipped 256 | left free on the card while the context grows |
| `NCX_VRAM_NVML` | on | asks NVML too what is free on the card (Windows, section 2). 0: CUDA alone, 2: writes both figures in the log |
| `NCX_PROFILE` | `<model>.profile` | file of expert counts, 0: none. `start.ps1` gives `experts.profile` |
| `NCX_RAM_GUARD` | 1.25,2 | the two limits of section 5 in GiB, 0: no guard |
| `NCX_FILE_RAM_GIB` | what is free | experts kept as pages of the model file |
| `NCX_EMB_COPY`, `NCX_TRUNK_ARENA` | off / on | a private copy of the embeddings in RAM (any value). One block of memory for the trunk |
| `NCX_TRUNK_WARM` | 8 | at the start, threads that read the trunk ahead of its copies to the card. 0: none |
| `NCX_CPU_PIN`, `NCX_CPU_REST` | on | one thread per physical core (Windows). Waiting threads rest, if the processor has `monitorx` |
| `NCX_IQ_W1T` | on | faster first product in upstream's reading kernels, used for reads of fewer than 64 tokens and when `NCX_C2_XPP=0` |
| `NCX_ROW_SAMPLE` | on | with a temperature: the tokens of a window drawn with one wait for the card. 0: two waits per row, same tokens |
| `NCX_SERVE_SUPER`, `NCX_SERVE_CKPT_STEP`, `NCX_SERVE_WARM` | 1 / 0 / on | 0: upstream's reading loop, 2: wide passes even for one chunk. Tokens between two checkpoints of a read, 0: 4,096 or more, negative: none. A warm-up of 600 tokens at the start |
| `NCX_C2_TIME`, `NCX_ROUTE_TRACE`, `NCX_DUMP_H`, `NCX_GOLDEN_WIN`, `NCX_XPP_ALONE` | off | for tests: time of each part of a token (2: of each graph, slower), file of the experts chosen, states of `golden`, `golden` in windows. The last one is only read by a test program: it times the new kernels alone |
| `NCX_REPLAY_BLOCK`, `NCX_REPLAY_NLL`, `NCX_REPLAY_WIN`, `NCX_REPLAY_READS` | 256, then off | for the new `replay` command, explained at the top of `ncx_c2_replay.inc` |

| Upstream's, set by `config.json` | Default in 0.2.41 | What it does |
|---|---|---|
| `NCX_CPU_ISA=avx2` | the best the processor has | instructions of the processor. The new kernels are AVX2. A processor with AVX-512 would take upstream's instead, never tried with this file |
| `NCX_RAM_KEEP_GIB=4.5` | 2 | RAM left free when the experts are loaded, for the kept conversations, the server and Windows |
| `NCX_SCRATCH_MAX=16` | 128 | transit slots on the card |
| `NCX_PP_STAGE=128,512` | 16 here | transit slots during a read. The second number, new, is for long ones |
| `NCX_PP_LM_MAX=32768` | 16384 here | longest pass |
| `NCX_PP_FRAC=0.92`, `NCX_PP_LM_FRAC=0.92` | 0.78, 0.35 | share of the expert slots a read may borrow |
| `NCX_SPEC_SAMPLED=1` | off | drafts for requests with a temperature |

In Strata 0.2.44, on NVIDIA cards, the longest pass is 32,768 too, its share of the slots 0.78 on 8 GB, and the drafts with a temperature are on from 11 GB up.

For a GGUF, five of upstream's defaults change. The processor computes missing experts on every PC with 6 threads or more: upstream stops it when the card is linked at 18 GB/s or more, when an RTX 30 or 40 holds 35 % of the experts, and below 8 threads (`NCX_CPU_EXPERTS=0` stops it here). Version 0.1 kept these rules, and wrote with upstream's slower path on such a PC. The others: `NCX_GDP_SCAN` 3 instead of 0, `NCX_ADMIT_MARGIN` 1.3 instead of 1, `NCX_CPU_SPIN_US` 2000 instead of 200, and `NCX_KEEP_HOMELESS` is off without a profile. The writing graphs and the new sparse attention need the attention cache in BF16 (`--kv bf16` in `config.json`). With another type, upstream's path does the work (not tried).

## 10. Limits, and what was not tested

- **Any other PC or card.** Everything ran on one RTX 5060, the code for RTX 30 and 40 too (section 7), except the RTX 5070 of section 8. None of the settings was tuned for another card. [README.md](README.md#another-card) says what to expect, from reading the code.
- **Less than 32 GB of RAM**, Linux, two cards.
- **AMD cards.** This engine is for NVIDIA cards only. The one in `engine/src/nemochonk/ncx_amd` is for the RX 7900 XTX: [amd/README.md](../amd/README.md).
- **Another file.** `setup.ps1` refuses another tokenizer or chat template, and the engine refuses a header that contradicts one of the 20 constants it is built with ([README.md](README.md#another-file)). The files that were tried are C2-Lite, `IQ2_XXS` and `IQ2_S`. Strata's own packs of this model family were not run with this build.
- **The end of the context.** The longest conversation reached 240,247 tokens and the longest text 250,000, out of 262,144.
- **Several requests at once.** They wait for each other. The other conversations wait in RAM, as many as the size in `config.json` allows (section 0).
- **No** grammar for tool calls, repetition penalties or `logprobs`. This is the same in upstream for this model. A request for penalties, `logit_bias` or `logprobs` gets an error 400.
- **Not measured**: KL with drafts after a long read, power, noise.
- **A small delay.** If the engine has written one token too many when the server warns the model or closes its thinking, it reads its reply again from the last checkpoint: 0.6 s seen for 608 tokens, 2.5 s for 3,856 after a prompt of 235,000, and 15 to 20 s at worst with the default limit (computed).
- **Who wrote it.** The code was written with Claude (Anthropic). The kernels were read again by a model from another vendor.

## 11. What comes from Strata, and what is new

**From Strata**: the engine `ncx` itself with its model code, GGUF reader, elastic context, expert slots, background exchanges, passes of several chunks, experts on the processor, drafter and check of the drafts; the server, the chat page and the tokenizer.

**New**, about 10,500 lines and 5,500 more of test programs, in `engine/src/nemochonk/ncx`:

- `ncx_iq_codec.cuh`, `ncx_pack.cpp` and neighbours: the formats Q2_K, Q5_K and Q6_K, the MTP block of the GGUF, experts kept as pages of the file. Version 0.2 also had its own IQ1_S: Strata 0.2.43 reads it, and its version is the one kept.
- `ncx_c2_step.*`, `ncx_c2_trunk.*`, `ncx_c2_experts.*`, `ncx_cpu_expert_c2.*`: writing. `ncx_c2_cache.inc`: choice of the experts on the card.
- `ncx_c2_*_pp.*`, `ncx_c2_assist.inc`: reading. `ncx_c2_replay.inc`, `ncx_c2_*test*`: speed on recorded text, checks of the kernels.
- Ideas taken from Strata after 0.2.43, in code of our own: the tokens of a window drawn in one wait (0.2.44), and the first steps of a drafter left out of its timing ([#11696](https://github.com/Niko1221/Strata/pull/11696)).
- `ncx_main.cu`, `ncx_serve.inc`: reading by parts, memory guard, the memory other programs hold on the card, wide passes and checkpoints in the server.

The changes of section 6 are in `terminal/serve`.

No code was copied from ggml or llama.cpp: `python tools/check_no_ggml.py --sources` reports 0 problems. Their sources were read to know the layout of the tensors, the graph of the model and the rounding of the activations. The codebooks of IQ1_S were already in Strata, with ggml's notice. [NOTICE.md](../engine/src/nemochonk/NOTICE.md) has the full note. Two programs of the checks, `ncx_c2_test` and `verify/llama_logits.py`, load their libraries at run time to compare numbers. The engine does not.
