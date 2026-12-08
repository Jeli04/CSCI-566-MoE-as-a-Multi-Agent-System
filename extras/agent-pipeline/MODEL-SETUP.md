# Pinned model and runtime

This handoff does not download or run the model. Use these exact artifacts for a separate reproduction.

## Weights

- Publisher: Allen Institute for AI.
- Repository: `allenai/OLMoE-1B-7B-0924-Instruct-GGUF`.
- Revision: `02ab6ea6894a8418eb14f6d8ee1bfb08bd298080`.
- File: `olmoe-1b-7b-0924-instruct-q4_k_m.gguf` (4,213,512,672 bytes).
- SHA-256: `8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`.
- [Official pinned model files](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/tree/02ab6ea6894a8418eb14f6d8ee1bfb08bd298080).

Download only the Q4_K_M file. The helper rejects a different quantization or file hash.

## Tokenizer and chat formatting

Tokenization uses the verified GGUF's embedded vocabulary. The bundled `assets/chat-template.jinja` comes from `allenai/OLMoE-1B-7B-0924-Instruct` at revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`.

Template SHA-256: `1ca918f1bbf9c4d4de517e7fc5d1fa80ce0be74fb8df8a66b74d931a6b8bdf0a`.

The worker checks the role markers and exactly one BOS token (50279), rejects context truncation, and disables prompt-cache reuse.

## Runtime

Use [official llama.cpp release b12211](https://github.com/ggml-org/llama.cpp/releases/tag/b12211), commit `7d7f02875`. Choose the distribution for your operating system and keep its bundled libraries intact. Point `--server` at its `llama-server` executable, not `llama-cli`.

The original run used the macOS Apple Silicon distribution with Metal. Its downloaded archive hash was `4da4edb437358d31d55938ad849d262ca31b0e0ffb35e9caedb727a0cd5a8f0f`; that archive hash must not be applied to other platform distributions. The configuration helper checks the executable's version without loading weights. The generated local configuration records its actual path and selected backend.

Docker must be running for execution checks. The evaluator records the actual image identity when a run begins. The current handoff does not newly validate CPU inference or a different machine's memory capacity.
