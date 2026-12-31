# Cascade 3 on gfx1151: checks and speed

The engine, the template and the tests are @aiordanescu's. v0.40.0 moved its matrices and its attention onto osmos's
kernels; the numbers it started from are at the end, as measured on @aiordanescu's machine.

## Speed

v0.40.0, 2026-12-31, Ryzen AI Max+ 395 (128 GB), ROCm 10.1, the file and commands of [README.md](README.md), no other
model loaded. "Before" is the same engine on its own FP32 kernels, on this machine.

| | before, 140 W | now, 140 W | before, 70 W | now, 70 W |
|---|---:|---:|---:|---:|
| 2,048-token prompt | 610 tok/s | 2,800 tok/s | 471 tok/s | 2,165 tok/s |
| 8,192-token prompt | 579 tok/s | 2,802 tok/s | 428 tok/s | 2,322 tok/s |
| decode after 2,048 tokens, 255 steps | 52.5 tok/s | 62.5 tok/s | 51.7 tok/s | 62.3 tok/s |
| decode after 32,000 tokens, 199 steps | | 58.9 tok/s | | |

Whole requests through `osmos-api` (`http_test.py`), a label given at the start and asked for at the end, greedy:

| prompt tokens | cold, 140 W | cold, 70 W | the same prompt again |
|---:|---:|---:|---:|
| 4,083 | 1.43 s (2,855 tok/s) | 1.78 s (2,294 tok/s) | 0.05 s |
| 32,083 | 12.25 s (2,619 tok/s) | 15.81 s (2,029 tok/s) | 0.05 s |
| 131,084 | 69.64 s (1,882 tok/s) | 98.29 s (1,334 tok/s) | 0.08 s |

Every answer was the right label, the tokens the same at both power settings. One cold read each.

## Correctness

| check | result |
|---|---|
| chat template against NVIDIA's rendering | 32 chats byte for byte, 8 refused (`tests/test_chat_cascade.c`) |
| token ids against NVIDIA's tokenizer | the same (`engine_test.py`, tokens) |
| every row's logits against the NumPy forward, 28 tokens | mean KL 0.0004, 28 of 28 top tokens the same |
| the same, 279 tokens | mean KL 0.011, median 0.0004, 271 of 279 top tokens the same |
| 32,000 tokens of code, a row every 128, F16 against FP32 attention | median KL 0.00006 past 8K, 248 of 250 top tokens the same, perplexity up 0.4-1.2 % |
| prompts read 2,048, 512, 7 and 1 at a time; 8,080 tokens 2,048 and 512 at a time | the same logits bit for bit, the same tokens |
| a kept prompt extended, replayed, evicted, reset, left | the tokens of a fresh read |
| a read of 8,080 tokens cancelled, asked again | went on from 4,096, the fresh read's answer |
| an input past F16's range (forced) | the request refused, the next one answered as before |
| sampling, refusals | a seed repeats; each bad request refused and the next one answered |
| the file's 401 tensor shapes and the block schedule, changed one at a time | each refused at load |
| `http_test.py`: chat, tool call, its result, typed arguments | as asked |

The FP32 kernels were within 4.4e-5 of the NumPy forward's logits (28 tokens); the difference above is what F16 costs.

## Not measured

Another engine's logits, answer quality on any benchmark, logits past 32,000 tokens, prompts past 131,084, and any GPU
but gfx1151. The long prompts through `osmos-api` are repeated filler around one fact.

## Where it started

2026-12-22, Ryzen AI Max+ 395 (128 GB), ROCm 7.2, on libosmos v0.35.3, the file and commands of [README.md](README.md).
No other model was loaded. v0.35.3 itself cannot run this model, so "first version" is this port's first draft
(on v0.35.1, 128-token chunks), measured the day before on the same machine and file.

| | first version | FP32 kernels |
|---|---:|---:|
| 279-token tool prompt, time to first token | 4.06 s | 0.54-0.55 s |
| decode after it, 56 steps | 31.1-31.2 tok/s | 52.1-53.7 tok/s |
| decode after a 24-token prompt, 199 steps | | 53.4-53.9 tok/s |
| decode after a 32,021-token prompt, 199 steps | | 47.3 tok/s |

Whole requests through `osmos-api`, a label given at the start and asked for at the end, greedy:

| prompt tokens | first version | FP32 kernels | the same prompt again |
|---:|---:|---:|---:|
| 4,083 | | 7.99 s (511 tok/s) | 0.07 s |
| 8,283 | 117.8 s | | |
| 32,083 | | 69.9 s (459 tok/s) | 0.10 s |
| 131,084 (first version: 131,161) | 2,677.7 s (49 tok/s) | 422.6 s (310 tok/s) | 0.21 s |

Every answer was the right label. The long prompts are one cold read each.
