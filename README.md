# LLM API spy proxy

A small proxy that sits between a coding agent (or any OpenAI-compatible client) and an
LLM API, and shows **exactly what is sent to the model**: system prompt, messages, tool
definitions, tool calls. It also shows what the model sends back, as it streams in.

It was written to teach how coding agents such as [opencode](https://opencode.ai) work
under the hood. The interface and code comments are in French.

## Features

- One server on `http://localhost:8765`:
  - `/v1/…` is the proxy (OpenAI-compatible: `chat/completions`, `models`, …);
  - `/` is a web UI. On the left is the list of requests. On the right are the request
    sent to the model (model, messages, tools…) and the response, updated live.
- The upstream is chosen from the model name, and the prefix is removed before the
  request is forwarded:
  - `albert:gpt-oss-120b` goes to [Albert](https://albert.api.etalab.gouv.fr), the
    French government's LLM API;
  - `ollama:gemma4:26b` goes to a local [Ollama](https://ollama.com).
- Each exchange is logged in `journal/` (next to the script):
  `NNN-requete.json` (the raw request), `NNN-requete.md` (the same request as
  readable text) and `NNN-reponse.txt` (the raw response).
- The Albert API key is added by the proxy, so the client never needs to know it. It is
  taken from `ALBERT_API_KEY`, or else from opencode's global configuration
  (`~/.config/opencode/opencode.json`, `provider.albert.options.apiKey`). The key is
  never displayed or logged.

## Usage

Requires [uv](https://docs.astral.sh/uv/). The script declares its own dependencies
(PEP 723), so there is nothing to install:

```sh
uv run proxy.py
# or, without cloning:
uv run https://raw.githubusercontent.com/bpiwowar/llm-api-spy-proxy/main/proxy.py
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--albert URL` | `https://albert.api.etalab.gouv.fr` | Albert API base URL |
| `--ollama URL` | `http://localhost:11434` | Ollama base URL |
| `--port N` | `8765` | Port of the proxy and the UI |
| `--sans-navigateur` | | Do not open the UI in a browser |

## Using it with opencode

Add a provider that points at the proxy, in `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "espion": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Via the spy proxy",
      "options": {
        "baseURL": "http://localhost:8765/v1",
        "apiKey": "added-by-the-proxy"
      },
      "models": {
        "albert:gpt-oss-120b": { "name": "albert:gpt-oss-120b (spy)" },
        "ollama:gemma4:26b": { "name": "ollama:gemma4:26b (spy)" }
      }
    }
  }
}
```

Then choose one of these models in opencode and watch the requests appear in the UI.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
