# Inkling 2 Mini on one RTX 3090: vLLM patches

[AI:claude-fable-5-2]

Single-GPU patches for serving
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on an RTX 3090 (sm_86)
with vLLM, rebased onto vLLM nightly `124544149d2b97548cbac09ded95dbe51da9255f`
(image `vllm/vllm-openai:nightly-124544149d2b97548cbac09ded95dbe51da9255f`).

This is a fork of [lulakien/inkling2-mini-3090-recipe](https://github.com/lulakien/inkling2-mini-3090-recipe). Go
there for the benchmarks, the tests behind them, the launchers, the 2-GPU profiles and the design notes. Its numbers
were measured on `vllm/vllm-openai:inkling-2-mini` with whole-file overlays, not on this rebase. The rebase is
checked statically only (the patches apply, the patched files parse, their vLLM imports resolve) and has not run on
a GPU.

## Patches

One patch per vLLM file. That nightly already runs on sm_86 with a software FP8 KV cache, so the recipe's port
overlays are not here. The 2-GPU host-memory collectives (`patches/hostar/` upstream, `VLLM_CEAR`) are not carried.

| effect | patches | switch |
|---|---|---|
| int8 per-channel weights, quantized at load, for attention qkvr, LM head, Markov head and drafter layers | `w8_gemm`, `inkling2_init`, `inkling2_model`, `inkling2_attention`, `inkling2_dspark`, `dspark_boot` | `VLLM_INKLING_W8=attn,head,markov,draft` |
| input embedding in pinned host memory | `inkling2_model`, `loop` | `VLLM_INKLING_EMBED_HOST=1` |
| `--cpu-offload-gb` / `--cpu-offload-params` for the routed experts of the layers after the loop core | `inkling2_model` | the two flags |
| split-KV full attention for long prompts | `inkling2_attention` | `VLLM_ATTN_SPLITK=5` |
| 2-pass `attn_res` for prefill (bit-identical) | `attn_res` | `VLLM_ATTN_RES_2PASS=1` |
| parallel MoE align | `moe_align_block_size` | `VLLM_ALIGN_MODE=auto` |
| short-conv cache backs only each step's tail | `sconv_ops`, `sconv_swa_attn` | `VLLM_SCONV_TAIL=1` |
| short-conv padding rows start past every request, so a tile that mixes real and padding rows keeps its cache taps | `inkling_sconv_ops` | |
| split-K skinny GEMM for the loop controllers and dynamic conv taps | `skinny_gemm`, `loop`, `sconv` | |
| smaller prompt-logprob chunks, so the KV cache is sized after a lower warm-up peak | `prompt_logprob` | `VLLM_PROMPT_LOGPROB_CHUNK=64` |
| KV margin floor and non-torch reserve overrides | `extensible_kv_cache` | `VLLM_KV_MARGIN_FLOOR_MB=512`, `VLLM_KV_NON_TORCH_RESERVE_MB=256` |
| portable KV write where `reshape_and_cache_flash` is built for sm_100 only | `fa_utils` | |

The switch values are the recipe's 262K single-GPU profile. It also serves with `--no-async-scheduling`,
`--kv-cache-dtype fp8` and DSpark speculative decoding (7 draft tokens).

## Applying

The patches apply to the `vllm` package of that commit, from the directory that holds `vllm/`:

```bash
cd "$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')"
for p in /path/to/patches/*.patch; do git apply "$p"; done
```

## License

Apache-2.0 (see `LICENSE`). The patches modify [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0).
