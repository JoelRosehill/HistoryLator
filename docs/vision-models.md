# Choosing the vision engine

## The number that decides it is VRAM, and only VRAM

System RAM does not add to it. A model runs on the graphics card or it does not
run on the graphics card, and 16 GB of system memory does not make an 11 GB
card into a 27 GB one.

What system RAM buys is the image pipeline, the browser, and room to work.
What it cannot buy is a bigger model on the GPU. There is a way to spend RAM on
a model, offloading layers to the CPU, and it runs at a small fraction of the
speed. For 8,750 line crops that is the difference between an afternoon and a
fortnight.

On the RTX 2080 Ti, 11 GB:

| | |
| --- | --- |
| Card | 11 GB |
| CUDA context, activations, KV cache | about 2.5 GB |
| **Budget for model weights** | **about 8.5 GB** |

## Two of the models in the config did not exist

`Qwen/Qwen3-VL-8B-Instruct-AWQ` and `Qwen/Qwen3-VL-30B-A3B-Instruct-AWQ` were
both named in the profiles, and neither is a real repository. Qwen publish no
AWQ build of Qwen3-VL at all.

This is worth knowing because of how it fails. Hugging Face answers **401
Unauthorized** for a repository that is not there, rather than 404, so that a
private repository cannot be discovered by probing. A typo therefore looks
exactly like a permissions problem, and the natural response is to go hunting
for an access token that was never needed.

## What exists and fits

Sizes are the sum of the weight files in each repository, read from the
Hugging Face API on 2026-09-13, not remembered.

| Model | Size | What it is |
| --- | --- | --- |
| cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit | 7.5 GB | Current default. A community 4-bit build, heavily used. |
| Qwen/Qwen2.5-VL-7B-Instruct-AWQ | 6.9 GB | Official Qwen, one generation older. |
| deepseek-ai/DeepSeek-OCR | 6.7 GB | Built for documents rather than general vision. |
| nanonets/Nanonets-OCR-s | 7.5 GB | Document OCR. |
| dots-studio/dots.ocr | 6.1 GB | Document OCR, smallest. |
| Qwen/Qwen3-VL-4B-Instruct | 8.9 GB | Half the parameters, no quantization at all. |

Too big for this card: InternVL3-14B-AWQ at 10.7 GB and chandra-ocr-2 at
10.6 GB leave nothing for the KV cache. Every FP8 build is unusable here
whatever its size, because FP8 needs compute capability 8.9 and Turing is 7.5.

`make compare-vision ARGS=--list` prints this from `config/vision-models.yaml`.

## None of them is ranked here, on purpose

A bigger model is not automatically a better reader of Baltic German cursive,
and the 2026 comparison this whole project is built around is the reason to be
careful: it found a vision model that scored **better** on character error rate
while silently modernizing exactly the spellings this book exists to preserve.

So `make compare-vision` measures two things against the 35 hand-verified lines
of page 54, and ranks on the second:

- **Error rate**, characters and words, against the verified transcription.
- **Writer forms kept**, counted separately: `musste`, `WachtMeister`,
  `KaffeKanne`, `Ausser` and the rest. A model that reads more accurately while
  normalizing these is the failure this project is built to avoid, not a better
  model.

## Running it

vLLM serves one model per process, so models cannot be swapped against a
running endpoint. One at a time, and each result is appended to the scoreboard
in `models/vision-scores.json`, so the table builds up over as many sittings as
it takes.

```
vllm serve cyankiwi/Qwen3-VL-8B-Instruct-AWQ-4bit \
    --dtype float16 --gpu-memory-utilization 0.85 --max-model-len 8192
make compare-vision                    # in another terminal
```

`--dtype float16` is not optional on this card. vLLM defaults to bfloat16,
which needs compute capability 8.0; Turing is 7.5, and the run dies *after* the
weights are loaded with an error that does not point at the cause.

Then stop the server, start the next model, and run it again.

```
make compare-vision ARGS=--table       # everything measured so far
```

A run where most lines come back empty is refused rather than recorded. A
server that was not running would otherwise land on the scoreboard as a model
that got everything wrong.
