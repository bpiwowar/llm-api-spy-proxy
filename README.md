# LLM API spy proxy

A small proxy that sits between a coding agent (or any OpenAI-compatible client) and
OpenAI-compatible LLM APIs. It shows **exactly what is sent to the model**: system
prompt, messages, tool definitions, tool calls. It also shows what the model sends back, as it streams in.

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
- The proxy adds the API keys itself, so the client never needs to know them. Keys are
  never stored, displayed or logged.

## Usage

Requires [uv](https://docs.astral.sh/uv/). The script declares its own dependencies
(PEP 723), so there is nothing to install. Run it with `uv run proxy.py`, or without
cloning with `uv run https://raw.githubusercontent.com/bpiwowar/llm-api-spy-proxy/main/proxy.py`.

First, add the upstream APIs. Each one has a name (the model prefix) and a base URL
(the part before `/chat/completions`):

```sh
uv run proxy.py add ollama http://localhost:11434/v1
uv run proxy.py add openai https://api.openai.com/v1
uv run proxy.py add albert https://albert.api.etalab.gouv.fr/v1 --key-env MY_ALBERT_KEY
uv run proxy.py list         # the upstreams, and where each key is found
uv run proxy.py rm openai
```

Then start the proxy, with no arguments:

```sh
uv run proxy.py              # same as: uv run proxy.py serve
```

`serve` also takes `--port N` (default `8765`) and `--no-browser` (do not open the UI).
Requests other than chat completions (e.g. `GET /v1/models`) go to the first upstream.

The API key of upstream `NAME` is read, in this order, from:

1. the environment variable given with `add --key-env VAR`;
2. `NAME_API_KEY` (e.g. `OPENAI_API_KEY`);
3. opencode's global configuration, `provider.NAME.options.apiKey` (`{env:VAR}` works).

Upstreams are saved in `~/.config/llm-api-spy-proxy/config.json`. Every command takes
`--config PATH` to use another file, for instance one per project.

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

Without `--model`, it adds every chat model the upstreams list (`GET /models`).
Embedding and other non-chat models are left out when the API says which is which: from
the model `type` (e.g. Albert), or from Ollama's own `/api/tags`, which gives each
model's capabilities. For Ollama, it also warns about models that cannot call tools.
You can also pick the models yourself:

```sh
uv run proxy.py opencode --project --model ollama:gemma4:26b --model albert:gpt-oss-120b
```

It uses the same upstreams as the proxy (and the same `--config`); give it the same
`--port` if you changed it. The resulting provider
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
