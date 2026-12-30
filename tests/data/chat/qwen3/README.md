# Qwen3 chat-template fixture

`chat_template.jinja` is the template of
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), unchanged, as llama.cpp keeps it in
`models/templates/Qwen-Qwen3-0.6B.jinja`.

- SHA-256: `87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5`
- License: Apache-2.0; see the repository's root `LICENSE` and `NOTICE`.

Tests use it for tool calls written as JSON objects between tags, in a format that also has a
reasoning block.
