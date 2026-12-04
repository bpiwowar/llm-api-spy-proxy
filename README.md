# LLM API spy proxy

A small proxy that sits between a coding agent (or any OpenAI-compatible client) and
OpenAI-compatible LLM APIs, and shows **exactly what is sent to the model**: system prompt, messages, tool
definitions, tool calls. It also shows what the model sends back, as it streams in.

It was written to teach how coding agents such as [opencode](https://opencode.ai) work
under the hood. The interface and code comments are in French.

## Features

- One server on `http://localhost:8765`:
  - `/v1/…` is the proxy, in front of any OpenAI-compatible API (OpenAI, Albert,
    Ollama, vLLM, OpenRouter…);
  - `/` is a web UI. On the left is the list of requests. On the right are the request
    sent to the model (model, messages, tools…) and the response, updated live.
- Several upstream APIs can be used at once. Each one has a name, and the model name's
  prefix picks the upstream. The prefix is removed before the request is forwarded:
  `ollama:gemma4:26b` goes to the `ollama` upstream as `gemma4:26b`.
- Each exchange is logged in `journal/` (next to the script):
  `NNN-requete.json` (the raw request), `NNN-requete.md` (the same request as
  readable text) and `NNN-reponse.txt` (the raw response).
- The proxy adds the API keys itself, so the client never needs to know them. The key
  of upstream `NAME` is read from `NAME_API_KEY` (e.g. `OPENAI_API_KEY`), or else from
  opencode's global configuration (`provider.NAME.options.apiKey`, `{env:VAR}` works).
  Keys are never displayed or logged.

## Usage

Requires [uv](https://docs.astral.sh/uv/). The script declares its own dependencies
(PEP 723), so there is nothing to install:

```sh
uv run proxy.py
# or, without cloning:
uv run https://raw.githubusercontent.com/bpiwowar/llm-api-spy-proxy/main/proxy.py
```

Upstreams are given as `--upstream NAME=URL`, where `URL` is the API's base URL (the
part before `/chat/completions`). You can repeat the option:

```sh
uv run proxy.py --upstream openai=https://api.openai.com/v1 \
                --upstream ollama=http://localhost:11434/v1
```

Without `--upstream`, the defaults are
`albert=https://albert.api.etalab.gouv.fr/v1` ([Albert](https://albert.api.etalab.gouv.fr),
the French government's LLM API) and `ollama=http://localhost:11434/v1`.
Requests other than chat completions (e.g. `GET /v1/models`) go to the first upstream.

Other options of `serve` (the default command): `--port N` (default `8765`) and
`--no-browser` (do not open the UI).

## Setting up opencode

The `opencode` command adds a provider that goes through the proxy (named `espion` by
default) to an opencode configuration. By default it **only shows the change** as a
diff. Add `--apply` to write the file; the old file is saved as `opencode.json.bak`.

```sh
uv run proxy.py opencode --global                 # ~/.config/opencode/opencode.json
uv run proxy.py opencode --project                # ./opencode.json
uv run proxy.py opencode --file path/to/opencode.json
uv run proxy.py opencode --global --apply         # write it
```

Without `--model`, it adds every chat model the upstreams list (`GET /models`). Some
APIs, such as Ollama, do not tell chat models from embedding models, so you may want to
pick models yourself:

```sh
uv run proxy.py opencode --project --model ollama:gemma4:26b --model albert:gpt-oss-120b
```

Give it the same `--upstream` and `--port` options as the proxy. The resulting provider
looks like this:

```json
{
  "provider": {
    "espion": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Via the spy proxy",
      "options": {
        "baseURL": "http://localhost:8765/v1",
        "apiKey": "added-by-the-proxy"
      },
      "models": {
        "ollama:gemma4:26b": { "name": "ollama:gemma4:26b (spy)" }
      }
    }
  }
}
```

Then pick one of these models in opencode and watch the requests appear in the UI.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
