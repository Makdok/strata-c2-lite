"""Probabilities of the official llama.cpp, position by position, on given token ids: the reference the engine is compared with.

  python llama_logits.py --llama DIR --model FILE.gguf PROMPTS.json OUT                                  the reference, in batches of 512 tokens
  python llama_logits.py --llama DIR --model FILE.gguf PROMPTS.json OUT2 --batch 1024 --reference OUT    the same llama.cpp in other batches: its own noise
  python llama_logits.py --llama DIR --check                                                             the structures of the DLL only: no model, no card

DIR is the folder of an official Windows release of llama.cpp, with its CUDA libraries. This program was written for build b13665 and has only run with it.
PROMPTS.json (make_prompts.py writes it) is a list of {"id": name, "ids": [token ids], "judged": N}. Only the last N positions are kept; all of them without "judged".

For each text it writes NAME.npz:
  ids         the token ids that were read
  positions   the positions that were kept: row i of the other arrays is about what follows ids[0] ... ids[positions[i]]
  top_ids     the 128 most likely next tokens, the best one first; top_logp: their log-probabilities (softmax over the whole vocabulary)
  logp_next   the log-probability of the token that really follows in the text
  ref_logp    with --reference: the log-probabilities at the 64 best ids of the reference
  settings    how this run was made
and without --reference also NAME.tids.bin, which the engine reads (golden --teacher-dir): int32 n, the n ids, then 64 ids per position, zeros where nothing was kept.

llama.dll does all the computing and is called through ctypes. The structures below follow the public header of that build (llama.h).
Before anything else, check() compares them with what the DLL itself writes, and refuses a DLL that differs.
"""
import argparse
import ctypes as C
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BUILD = "b13665"
SHARED = 64                      # ids per position for which the engine gives its own probability back
EXPERTS = rb"_exps\."            # the tensors of the routed experts: kept in RAM, as llama-server does with -cmoe; everything else goes to the card

ptr, i32, u32, f32, size, flag = C.c_void_p, C.c_int32, C.c_uint32, C.c_float, C.c_size_t, C.c_bool


def structure(name, *rows):
    """A C structure from (field, type, default value) rows."""
    return type(name, (C.Structure,), {"_fields_": [r[:2] for r in rows], "defaults": {r[0]: r[2] for r in rows}})


ModelParams = structure(
    "llama_model_params",
    ("devices", ptr, None), ("tensor_buft_overrides", ptr, None), ("n_gpu_layers", i32, -1), ("split_mode", i32, 1), ("load_mode", i32, -1), ("lazy_mode", i32, 1),
    ("main_gpu", i32, 0), ("tensor_split", ptr, None), ("progress_callback", ptr, None), ("progress_callback_user_data", ptr, None), ("kv_overrides", ptr, None),
    ("vocab_only", flag, False), ("check_tensors", flag, False), ("use_extra_bufts", flag, True), ("no_host", flag, False), ("no_alloc", flag, False),
    ("load_mtp", flag, False))
ContextParams = structure(
    "llama_context_params",
    ("n_ctx", u32, 512), ("n_batch", u32, 2048), ("n_ubatch", u32, 512), ("n_seq_max", u32, 1), ("n_rs_seq", u32, 0), ("n_outputs_max", u32, 0),
    ("n_outputs_max_per_seq", u32, 1), ("n_threads", i32, 4), ("n_threads_batch", i32, 4), ("ctx_type", i32, 0), ("rope_scaling_type", i32, -1),
    ("pooling_type", i32, -1), ("attention_type", i32, -1), ("flash_attn_type", i32, -1), ("rope_freq_base", f32, 0.0), ("rope_freq_scale", f32, 0.0),
    ("yarn_ext_factor", f32, -1.0), ("yarn_attn_factor", f32, -1.0), ("yarn_beta_fast", f32, -1.0), ("yarn_beta_slow", f32, -1.0), ("yarn_orig_ctx", u32, 0),
    ("cb_eval", ptr, None), ("cb_eval_user_data", ptr, None), ("type_k", i32, 1), ("type_v", i32, 1), ("moe_cache_size", size, 0), ("moe_cache_cpu_share", f32, 0.0),
    ("kv_offload_dir", ptr, None), ("abort_callback", ptr, None), ("abort_callback_data", ptr, None), ("embeddings", flag, False), ("offload_kqv", flag, True),
    ("no_perf", flag, True), ("op_offload", flag, True), ("swa_full", flag, True), ("kv_unified", flag, False), ("samplers", ptr, None), ("n_samplers", size, 0),
    ("ctx_other", ptr, None))
Batch = structure("llama_batch", ("n_tokens", i32, 0), ("token", ptr, None), ("embd", ptr, None), ("pos", ptr, None), ("n_seq_id", ptr, None), ("seq_id", ptr, None),
                  ("logits", ptr, None))
Placement = structure("llama_model_tensor_buft_override", ("pattern", C.c_char_p, None), ("buft", ptr, None))
Override = structure("llama_model_kv_override", ("tag", i32, 0), ("key", C.c_char * 128, b""), ("value", C.c_int64 * 16, 0))          # tag 0: an integer


def say(*a):
    print(*a, file=sys.stderr, flush=True)


def written(function, *args):
    """What a function that returns a structure really writes: its bytes, and how many up to the last one it touched.
    On 64-bit Windows the caller passes the address of such a result as a hidden first argument. So the function is called twice, on a large buffer filled with
    0 and then with 255: the bytes that are the same both times are the ones it wrote."""
    call = C.CFUNCTYPE(ptr, ptr, *map(type, args))(C.cast(function, ptr).value)
    results = []
    for fill in (0, 255):
        buffer = (C.c_ubyte * 2048)(*[fill] * 2048)
        call(C.addressof(buffer), *args)
        results.append(bytes(buffer))
    return results[0], max((i + 1 for i in range(2048) if results[0][i] == results[1][i]), default=0)


class Llama:
    def __init__(self, folder, log=None):
        """Loads the DLLs and checks them. Nothing touches the card here."""
        self.folder = os.path.abspath(folder)
        if not os.path.isfile(os.path.join(self.folder, "llama.dll")):
            raise SystemExit(f"no llama.dll in {self.folder}: give the folder of the llama.cpp release {BUILD} for Windows")
        os.environ["PATH"] = self.folder + os.pathsep + os.environ.get("PATH", "")          # ggml-cuda.dll looks for the CUDA libraries there
        self.L, self.G, self.B = (C.CDLL(os.path.join(self.folder, x)) for x in ("llama.dll", "ggml.dll", "ggml-base.dll"))
        self.context = self.model = None
        self.prototypes()
        self.errors, self.overridden, self.devices = [], set(), []
        self.log = open(log, "w", encoding="utf-8", buffering=1) if log else None
        self.receive = C.CFUNCTYPE(None, C.c_int, C.c_char_p, ptr)(self.message)            # kept here because the DLL keeps calling it
        self.L.llama_log_set(self.receive, None)
        self.check()

    def prototypes(self):
        L, G, B = self.L, self.G, self.B
        for library, name, result, *args in (
                (L, "llama_log_set", None, ptr, ptr), (L, "llama_version", C.c_char_p), (L, "llama_backend_init", None),
                (L, "llama_model_default_params", ModelParams), (L, "llama_context_default_params", ContextParams), (L, "llama_batch_get_one", Batch, ptr, i32),
                (L, "llama_model_load_from_file", ptr, C.c_char_p, ModelParams), (L, "llama_model_free", None, ptr),
                (L, "llama_init_from_model", ptr, ptr, ContextParams), (L, "llama_free", None, ptr), (L, "llama_n_ubatch", u32, ptr),
                (L, "llama_model_get_vocab", ptr, ptr), (L, "llama_vocab_n_tokens", i32, ptr), (L, "llama_get_memory", ptr, ptr), (L, "llama_memory_clear", None, ptr, flag),
                (L, "llama_decode", i32, ptr, Batch), (L, "llama_synchronize", None, ptr), (L, "llama_get_logits_ith", ptr, ptr, i32),
                (G, "ggml_backend_load_all_from_path", None, C.c_char_p), (B, "ggml_backend_cpu_buffer_type", ptr)):
            try:
                f = getattr(library, name)
            except AttributeError:
                raise SystemExit(f"{self.folder}: this llama.cpp has no function {name}. Use the release {BUILD}.") from None
            f.restype, f.argtypes = result, args

    def message(self, level, text, _):
        t = (text or b"").decode("utf-8", "replace")
        if self.log:
            self.log.write(t)
        if "Using metadata override" in t:
            self.overridden.add(t.split("'")[1])
        if "using device" in t:
            self.devices.append(t.split("using device", 1)[1].strip())
        if level == 4:                                                                       # an error
            self.errors.append(t.strip())
            say("[llama.cpp]", t.rstrip())

    def check(self):
        """Size, place and default value of every field of the three structures that are passed by value, against what the DLL writes."""
        self.version = (self.L.llama_version() or b"?").decode()
        tokens = (i32 * 3)(1, 2, 3)
        where = C.addressof(tokens)
        wrong = []
        for s, expected, *call in ((ModelParams, ModelParams.defaults, self.L.llama_model_default_params), (ContextParams, ContextParams.defaults, self.L.llama_context_default_params),
                                   (Batch, {**Batch.defaults, "n_tokens": 3, "token": where}, self.L.llama_batch_get_one, ptr(where), i32(3))):
            data, end = written(*call)
            last = getattr(s, s._fields_[-1][0])
            if not last.offset + last.size <= end <= C.sizeof(s):
                wrong.append(f"{s.__name__}: the DLL writes {end} bytes, {last.offset + last.size} to {C.sizeof(s)} expected")
            got = s.from_buffer_copy(data)
            wrong += [f"{s.__name__}.{k} is {getattr(got, k)!r} by default, {v!r} expected" for k, v in expected.items() if getattr(got, k) != v]
        if wrong:
            raise SystemExit(f"The llama.dll of {self.folder} (version {self.version}) is not laid out like the one of build {BUILD}. Using it would give wrong results or a crash, "
                             f"so it is refused. Take the release {BUILD}.\n  " + "\n  ".join(wrong[:12]) + (f"\n  and {len(wrong) - 12} more" if len(wrong) > 12 else ""))

    def load(self, path, override=""):
        self.G.ggml_backend_load_all_from_path(self.folder.encode())
        self.L.llama_backend_init()
        p = self.L.llama_model_default_params()
        p.n_gpu_layers = 99
        self.placement = (Placement * 2)(Placement(EXPERTS, self.B.ggml_backend_cpu_buffer_type()), Placement(None, None))
        p.tensor_buft_overrides = C.cast(self.placement, ptr)
        if override:
            pairs = [x.split("=") for x in override.split(",")]
            self.changes = (Override * (len(pairs) + 1))(*[Override(0, k.encode(), (C.c_int64 * 16)(int(v))) for k, v in pairs])
            p.kv_overrides = C.cast(self.changes, ptr)
        self.model = self.L.llama_model_load_from_file(os.path.abspath(path).encode(), p)
        if not self.model:
            raise SystemExit(f"llama.cpp did not load {path}: {self.errors[-3:]}")
        if not self.devices:
            say("WARNING: llama.cpp found no graphics card, so the processor computes everything. That is very slow, and llama.cpp can have much less noise there than on the card. "
                f"The CUDA 13.5 files of {BUILD} need an NVIDIA driver 580 or newer, and the content of both zips in the same folder.")
        if override and self.overridden != {k for k, _ in pairs}:
            raise SystemExit(f"llama.cpp did not take these settings: {sorted({k for k, _ in pairs} - self.overridden)}")
        self.vocabulary = self.L.llama_vocab_n_tokens(self.L.llama_model_get_vocab(self.model))

    def open(self, n_ctx, batch, outputs, threads, cache_mib=0, cpu_share=0.0):
        """The logical batch is also the physical one: the text is computed in exactly the pieces that were asked for."""
        p = self.L.llama_context_default_params()
        p.n_ctx, p.n_batch, p.n_ubatch, p.n_outputs_max = n_ctx, batch, batch, outputs
        p.n_threads = p.n_threads_batch = threads
        p.flash_attn_type = 1                                                                # on
        p.moe_cache_size, p.moe_cache_cpu_share = cache_mib << 20, cpu_share
        self.context = self.L.llama_init_from_model(self.model, p)
        if not self.context:
            raise SystemExit(f"llama.cpp did not start: {self.errors[-3:]}. Not enough memory on the card? A smaller --batch or shorter texts need less.")
        if self.L.llama_n_ubatch(self.context) != batch:
            raise SystemExit(f"llama.cpp computes batches of {self.L.llama_n_ubatch(self.context)} tokens instead of {batch}")
        self.memory, self.batch = self.L.llama_get_memory(self.context), batch
        self.place, self.one, self.zero = np.zeros(batch, np.int32), np.ones(batch, np.int32), np.zeros(1, np.int32)
        self.sequence = np.full(batch, self.zero.ctypes.data, np.uint64)

    def decode(self, ids, start, skip):
        """Reads at most one batch of ids from the position start on. Returns the rows of logits after the first `skip` tokens (memory of the DLL), or None."""
        n = len(ids)
        ids = np.ascontiguousarray(ids, np.int32)
        self.place[:n] = np.arange(start, start + n)
        wanted = (np.arange(n) >= skip).astype(np.int8)
        r = self.L.llama_decode(self.context, Batch(n, ids.ctypes.data, None, self.place.ctypes.data, self.one.ctypes.data, self.sequence.ctypes.data, wanted.ctypes.data))
        if r:
            raise SystemExit(f"llama_decode answered {r} at position {start}: {self.errors[-3:]}")
        if skip >= n:
            self.L.llama_synchronize(self.context)
            return None
        first, last = (self.L.llama_get_logits_ith(self.context, i) for i in (skip, n - 1))
        if not first or last - first != (n - 1 - skip) * self.vocabulary * 4:
            raise SystemExit("the rows of logits do not follow one another in memory")
        return np.ctypeslib.as_array((f32 * ((n - skip) * self.vocabulary)).from_address(first)).reshape(n - skip, self.vocabulary)

    def close(self):
        if self.context:
            self.L.llama_free(self.context)
        if self.model:
            self.L.llama_model_free(self.model)
        self.context = self.model = None


def read(llama, pool, name, ids, kept, top, ref=None):
    """Reads one text and returns the arrays of its last `kept` positions. ref: the 64 best ids of the reference, row by row."""
    n, first = len(ids), len(ids) - kept
    best, logp, after = np.zeros((kept, top), np.int32), np.zeros((kept, top), np.float32), np.full(kept, np.nan, np.float32)
    at_ref = None if ref is None else np.zeros(ref.shape, np.float32)

    def row(j, x):
        d = x - x.max()
        total = float(np.exp(d).sum(dtype=np.float64))
        if not math.isfinite(total):
            raise SystemExit(f"{name}: llama.cpp gave logits that are not numbers at position {first + j}")
        lse = math.log(total)
        c = np.argpartition(d, len(d) - top)[len(d) - top:]
        c = c[np.lexsort((c, -d[c]))]                                                        # equal logits: the smallest id first
        best[j], logp[j] = c, d[c].astype(np.float64) - lse
        if first + j + 1 < n:
            after[j] = float(d[ids[first + j + 1]]) - lse
        if ref is not None:
            at_ref[j] = d[ref[j]].astype(np.float64) - lse

    llama.L.llama_memory_clear(llama.memory, True)
    begin = shown = time.time()
    for start in range(0, n, llama.batch):
        skip = max(0, first - start)
        rows = llama.decode(ids[start:start + llama.batch], start, skip)
        if rows is not None:
            list(pool.map(row, range(start + skip - first, start + skip - first + len(rows)), rows))
        if time.time() - shown > 30:
            shown = time.time()
            say(f"  {name}: {min(n, start + llama.batch):,} of {n:,} tokens, {shown - begin:.0f} s")
    arrays = dict(ids=ids, positions=np.arange(first, n, dtype=np.int32), top_ids=best, top_logp=logp, logp_next=after)
    return arrays if ref is None else dict(arrays, ref_logp=at_ref)


def write_teacher(path, ids, positions, best):
    table = np.zeros((len(ids), SHARED), "<i4")
    table[positions] = best[:, :SHARED]
    with open(path, "wb") as f:
        for x in (np.array([len(ids)]), ids, table):
            f.write(x.astype("<i4").tobytes())


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("prompts", nargs="?", help="PROMPTS.json")
    a.add_argument("out", nargs="?", help="folder to write in")
    a.add_argument("--llama", required=True, metavar="DIR", help="folder with llama.dll")
    a.add_argument("--model", metavar="FILE.gguf")
    a.add_argument("--batch", type=int, default=512, help="tokens computed together (default 512); 1 = one at a time, as when writing")
    a.add_argument("--reference", default="", metavar="OUT", help="an earlier run without this option: this one becomes a candidate to compare with it")
    a.add_argument("--keep", type=int, default=0, metavar="N", help="keep the last N positions, whatever the file of prompts says")
    a.add_argument("--only", default="", metavar="NAME,NAME", help="only these texts")
    a.add_argument("--top", type=int, default=128, help="ids kept per position (default 128, at least 64)")
    a.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 8), help="processor threads (default 8, or all of them if there are fewer)")
    a.add_argument("--expert-cache-mib", type=int, default=0, metavar="N", help="expert cache of llama.cpp on the card; reading is faster with 900 if the card has room (default 0)")
    a.add_argument("--expert-cpu-share", type=float, default=0.0, metavar="X", help="with the cache: share of the other experts left to the processor, 0.6 for example (default 0)")
    a.add_argument("--override", default="", metavar="KEY=INT", help="replace a setting of the model, to see that the comparison notices a wrong engine; needs --reference")
    a.add_argument("--check", action="store_true", help="check the DLL and stop")
    o = a.parse_intermixed_args()
    if o.check:
        print(f"llama.dll (version {Llama(o.llama).version}): structures and default values as in build {BUILD}")
        return
    if not (o.prompts and o.out and o.model):
        a.error("PROMPTS.json, OUT and --model are needed")
    if o.override and not o.reference:
        a.error("--override makes llama.cpp wrong on purpose: it can only be a candidate, so it needs --reference")
    if o.batch < 1 or o.top < SHARED:
        a.error("--batch must be at least 1 and --top at least 64")
    out, only = Path(o.out), set(filter(None, o.only.split(",")))
    texts = [p for p in json.loads(Path(o.prompts).read_text(encoding="utf-8")) if not only or p["id"] in only]
    if not texts:
        raise SystemExit(f"nothing to read in {o.prompts}")
    work = []
    for p in texts:                                                                          # everything that can be wrong is seen before the model is loaded
        ids = np.array(p["ids"], np.int32)
        kept, ref = min(len(ids), o.keep or p.get("judged") or len(ids)), None
        if o.reference:
            file = Path(o.reference) / (p["id"] + ".npz")
            if not file.is_file():
                raise SystemExit(f"{file} does not exist. Make the reference first: a run without --reference (step 2 of README.md)")
            with np.load(file) as z:
                positions = np.arange(len(ids) - kept, len(ids))
                if not np.array_equal(z["ids"], ids) or not np.isin(positions, z["positions"]).all():
                    raise SystemExit(f"{p['id']}: the reference in {o.reference} was made from other tokens or kept fewer positions")
                ref = z["top_ids"][np.searchsorted(z["positions"], positions), :SHARED]
        work.append((p["id"], ids, kept, ref))
    out.mkdir(parents=True, exist_ok=True)
    begin = time.time()
    llama = Llama(o.llama, out / "llama.log")
    say(f"llama.cpp {llama.version}, loading {Path(o.model).name}")
    llama.load(o.model, o.override)
    if max(int(ids.max()) for _, ids, _, _ in work) >= llama.vocabulary:
        raise SystemExit(f"{o.prompts} has token ids beyond the {llama.vocabulary:,} of this model")
    n_ctx = (max(len(ids) for _, ids, _, _ in work) + 255) // 256 * 256
    llama.open(n_ctx, o.batch, min(o.batch, max(kept for _, _, kept, _ in work)), o.threads, o.expert_cache_mib, o.expert_cpu_share)
    settings = dict(llama=llama.version, model=Path(o.model).name, bytes=os.path.getsize(o.model), batch=o.batch, context=n_ctx, threads=o.threads,
                    expert_cache_mib=o.expert_cache_mib, expert_cpu_share=o.expert_cpu_share, **({"override": o.override} if o.override else {}))
    say(f"loaded in {time.time() - begin:.0f} s, context {n_ctx:,}, batches of {o.batch}")
    with ThreadPoolExecutor(o.threads) as pool:
        for name, ids, kept, ref in work:
            t = time.time()
            arrays = read(llama, pool, name, ids, kept, o.top, ref)
            seconds = time.time() - t
            np.savez(out / (name + ".npz"), settings=np.array(json.dumps(dict(settings, seconds=round(seconds, 1)))), **arrays)
            if ref is None:
                write_teacher(out / (name + ".tids.bin"), ids, arrays["positions"], arrays["top_ids"])
            say(f"{name}: {len(ids):,} tokens in {seconds:.1f} s ({len(ids) / seconds:.0f} tok/s), {kept:,} positions kept, mean loss {-np.nanmean(arrays['logp_next']):.4f}")
    llama.close()
    say(f"done in {time.time() - begin:.0f} s: {out}")


if __name__ == "__main__":
    main()
