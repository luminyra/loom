<img align="right" src="https://images.luminyra.dev/luminyra/github/loom/logo-v5.webp" alt="A wooden loom weaving a coral cloth." width="96" height="96">

# loom

[![Go Reference](https://pkg.go.dev/badge/github.com/luminyra/loom.svg)](https://pkg.go.dev/github.com/luminyra/loom)
[![CI](https://github.com/luminyra/loom/actions/workflows/ci.yml/badge.svg)](https://github.com/luminyra/loom/actions/workflows/ci.yml)
[![Go Report Card](https://goreportcard.com/badge/github.com/luminyra/loom)](https://goreportcard.com/report/github.com/luminyra/loom)
[![Go 1.27+](https://img.shields.io/badge/Go-1.27%2B-00ADD8?logo=go&logoColor=white)](https://go.dev/doc/devel/release)

loom translates LLM API traffic between provider dialects. An AI gateway uses it to serve a client that speaks one API, such as Claude Code with the Anthropic Messages API, from an upstream that speaks another, such as an OpenAI-compatible provider. loom converts the request, response, stream and error bodies, and reports the token usage to bill. It does no networking, so routing, keys, retries and billing stay in the gateway. A loom weaves separate threads into one cloth.

- **Four dialects.** OpenAI Chat Completions (official and compatible providers), the OpenAI Responses API, the Anthropic Messages API and the Gemini API, each in its own package behind one `Dialect` interface.
- **Passthrough first.** Between the same dialect a body passes through byte for byte with only the model replaced, so features loom does not model keep working.
- **Cheap routing.** `Peek` reads the model, stream flag and token limit from any request in a few microseconds without decoding the messages.
- **Streams with usage.** `TranslateStream` converts server-sent events as they arrive, flushes after each one and returns normalized `Usage`, with cache reads and cache writes in separate buckets. OpenAI Chat upstreams are asked for usage automatically. A `Summary` names the upstream's response ID, model and stop reason for traces.
- **Honest about losses.** Features the target cannot express are reported through a callback, or rejected with `Strict`. Requests that need provider-side state fail with `ErrStateful` instead of silently losing context.
- **Agent-ready.** Tools, reasoning with signatures, images, documents and JSON schema output, with tool call histories repaired for the strict providers.
- **Web search.** The providers' built-in web search, its results and the citations that bind the answer to them translate between dialects, with the searches counted for billing.

<p align="center"><img src="https://images.luminyra.dev/luminyra/github/loom/cover-v4.webp" alt="A shuttle weaves separate threads into a patterned cloth." width="640"></p>

Stream decoding requires a terminal signal. Chat Completions accepts a non-empty finish_reason for choice zero or `[DONE]`, Messages uses `message_stop`, Responses uses completed or incomplete, and Gemini uses a finish or block reason. Early EOF sends a terminal error event and returns `loom.ErrTruncated`, including on passthrough. An upstream error is forwarded and returned as `*loom.Error` without a success terminator. Usage observed so far is retained.

## Contents

- [When to use it](#when-to-use-it) · [Install](#install) · [Getting started](#getting-started)
- [Common tasks](#common-tasks) · [How it works](#how-it-works) · [What gets lost](#what-gets-lost)
- [API at a glance](#api-at-a-glance) · [Development](#development)

## When to use it

Use loom in a gateway or proxy that puts several LLM providers behind the APIs that clients already speak. It suits a personal or team pool of provider accounts as well as an internal model gateway.

loom covers the chat endpoints: Chat Completions, Responses, Messages and generateContent, and, in the [realtime](#realtime-voice) package, the realtime voice APIs. Other endpoints, such as embeddings, images or token counting, should be passed through only to an upstream of the same dialect. loom does not disguise clients, manage sessions or call providers, and it does not convert the providers' built-in server tools between dialects, except [web search](#web-search). [What gets lost](#what-gets-lost) says where audio input goes.

## Install

```sh
go get github.com/luminyra/loom
```

loom requires Go 1.27 or later. It depends only on the standard library and `github.com/luminyra/trans/sse`.

## Getting started

<p align="center"><a href="https://images.luminyra.dev/luminyra/github/loom/demo-v4.webp"><img src="https://images.luminyra.dev/luminyra/github/loom/demo-v4.webp" alt="loom moves the Anthropic system instruction into the first OpenAI Chat message and remaps the model." width="760"></a></p>

A handler that accepts Anthropic Messages requests and sends them to an OpenAI-compatible provider:

```go
func messages(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 32<<20))
	if err != nil {
		http.Error(w, err.Error(), http.StatusRequestEntityTooLarge)
		return
	}
	info, err := loom.Peek(body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	opts := loom.Options{Model: "deepseek-chat"} // chosen from info.Model
	out, err := loom.TranslateRequest(body, anthropic.Dialect, openai.Compat, opts)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	resp, err := upstream(r.Context(), out) // POST /v1/chat/completions
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	defer resp.Body.Close()

	opts.Model = info.Model // answer with the model the client asked for
	switch {
	case resp.StatusCode >= 400:
		b, _ := io.ReadAll(resp.Body)
		status, eb := loom.TranslateError(resp.StatusCode, b, openai.Compat, anthropic.Dialect)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		w.Write(eb)
	case info.Stream:
		w.Header().Set("Content-Type", "text/event-stream")
		usage, err := loom.TranslateStream(r.Context(), resp.Body, openai.Compat, anthropic.Dialect, w, opts)
		bill(usage, err)
	default:
		b, _ := io.ReadAll(resp.Body)
		out, usage, err := loom.TranslateResponse(b, openai.Compat, anthropic.Dialect, opts)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadGateway)
			return
		}
		bill(usage, nil)
		w.Header().Set("Content-Type", "application/json")
		w.Write(out)
	}
}
```

`Options.Model` is the upstream model when translating a request and the client's model when translating the answer. Both directions use the same functions with the dialects swapped.

## Common tasks

### Pick a dialect

| Package | Value | Speaks |
| --- | --- | --- |
| `openai` | `Dialect` | OpenAI Chat Completions on api.openai.com: `max_completion_tokens`, no reasoning history |
| `openai` | `Compat` | OpenAI-compatible providers such as DeepSeek, vLLM or OpenRouter: `max_tokens`, `top_k`, `reasoning_content` |
| `responses` | `Dialect` | OpenAI Responses API, stateless (`store: false`, encrypted reasoning) |
| `anthropic` | `Dialect` | Anthropic Messages API |
| `gemini` | `Dialect` | Gemini API `generateContent` and `streamGenerateContent?alt=sse` |

Gemini names the model and streaming in the URL rather than the body. Build the upstream URL from `Options.Model` and `Info.Stream`, and for a Gemini client take the model from its URL before calling `TranslateRequest`.

One event of a stream may be up to 64 MiB, since it can hold a whole generated image.

### Pass a request through

When the client and the upstream speak the same dialect, `TranslateRequest` only replaces the model, and `TranslateResponse` and `TranslateStream` copy the bytes while reading the usage. With `Options.Model` set they also name that model in the response, so a client that asked for an alias sees the alias: the `model` of an OpenAI Chat completion and of each chunk, the `model` of a Responses response and of the `response` in its lifecycle events, the `model` of an Anthropic message and of `message_start`, and Gemini's `modelVersion`. Only that member's bytes change:

```go
out, err := loom.TranslateRequest(body, responses.Dialect, responses.Dialect, loom.Options{Model: "gpt-5-mini"})
```

For OpenAI Chat, a streamed request that does not ask for usage gets `stream_options.include_usage` added, and `TranslateStream` holds back the extra usage chunk unless `Options.IncludeUsage` (from `Info.IncludeUsage`) says the client wanted it. Use `RewriteModel` alone for endpoints loom does not translate, and `RewriteResponseModel` for a response body alone; dialects implement `ModelRewriter`.

### Control losses

Every translation that drops something calls `Options.Loss` with a short feature name, such as `"top_k"`, `"json mode"` or `"openai seed"`. Log them, count them, or refuse:

```go
_, err := loom.TranslateRequest(body, openai.Dialect, anthropic.Dialect, loom.Options{Loss: loom.Strict})
if errors.Is(err, loom.ErrLossy) {
	// route to an OpenAI upstream instead
}
```

### Keep vendor extensions

A member that the client's dialect does not define, such as Volcengine's `thinking` or DashScope's `enable_thinking` on a Chat Completions request, is kept in `Request.Extra` and dropped when the request is translated to another dialect. List the ones the target accepts in `Options.Passthrough` to keep them: each is written to the translated body as it came, unless the encoded body already has a member of that name, and is not reported as lost. `EncodeRequest` does the same for a `Request` you decoded yourself. Only top-level members pass, and only those you list; a same-dialect request passes through whole anyway.

```go
out, err := loom.TranslateRequest(body, openai.Compat, responses.Dialect, loom.Options{Model: "doubao-seed-2-0", Passthrough: []string{"thinking"}})
```

### Route stateful requests

A Responses request with `previous_response_id`, `conversation` or item references only works on the provider that stored the earlier response. `Info.Stateful` flags it before routing, and translating it to another dialect fails with `ErrStateful`. Send it to an OpenAI Responses upstream, ideally the same account.

### Bill usage

`TranslateResponse` and `TranslateStream` return `Usage` in non-overlapping buckets: `Input` is uncached input, `CacheRead`, `CacheWrite5m` and `CacheWrite1h` are the cached parts, and `Output` includes `Reasoning`. `TotalInput` and `Total` add them up. `TranslateStream` returns the usage seen so far when a stream fails part way.

`CacheWrite5m` and `CacheWrite1h` stand for a provider's short and long cache lifetime: OpenAI's 30-minute writes count as `CacheWrite5m` and its 12-hour writes as `CacheWrite1h`. xAI counts reasoning beside the completion tokens; when the reported total shows that, loom adds it to `Output`.

`WebSearches` counts the searches billed. `OtherCalls` counts what a provider bills or runs beside the answer's tokens, such as image generation, code containers, file searches and other models' turns, which the token counts leave out. `ServiceTier` is the tier or speed the provider says it served. `Response.Unseen`, and a stream decoder's `UnseenCounter`, count the bytes of output that the neutral form has no place for: choices beyond the first and the input of custom tools.

Requests nested deeper than 200 levels are malformed.

### Trace the answer

Set `Options.Summary` to learn who answered: the upstream's response `ID`, the `Model` it reports (often a dated snapshot, and never the alias that `Options.Model` puts in the client's body), why it stopped as a normalized `Stop` and as the provider's own `RawStop`, and the `Usage`. A stream fills it as events arrive, so it is complete when `TranslateStream` returns, and holds what was seen when the stream fails part way. These map onto OpenTelemetry's `gen_ai.response.id`, `gen_ai.response.model` and `gen_ai.response.finish_reasons`:

```go
var sum loom.Summary
usage, err := loom.TranslateStream(ctx, resp.Body, openai.Compat, anthropic.Dialect, w, loom.Options{Model: info.Model, Summary: &sum})
span.SetAttributes(
	attribute.String("gen_ai.response.id", sum.ID),
	attribute.String("gen_ai.response.model", sum.Model),
	attribute.StringSlice("gen_ai.response.finish_reasons", []string{sum.RawStop}),
)
```

`RawStop` is OpenAI Chat's `finish_reason`, Anthropic's `stop_reason`, Gemini's `finishReason` or prompt `blockReason`, and for the Responses API the `incomplete_details.reason` of an incomplete response or else its `status`. It is empty when the upstream named no reason, while `Stop` is then `StopEnd`. A passthrough response is decoded once more to fill the summary.

### Web search

The providers' built-in web search translates between dialects. `Request.WebSearch` asks for it, with the options the dialects share: `Required` (search before answering), `MaxUses`, `AllowedDomains`, `BlockedDomains`, an approximate `Location` and OpenAI's `ContextSize`. Each dialect reads and writes its own switch:

| Dialect | Request | Results | Citations |
| --- | --- | --- | --- |
| Responses | a `web_search` tool (`web_search_preview` and dated variants read too), `filters`, `user_location`, `search_context_size`; `max_tool_calls`; a tool choice naming it, or `"required"` when it is the only tool; `include` gets `web_search_call.action.sources` | `web_search_call` items with `action.query` and `action.sources` | `url_citation` annotations, also streamed as `response.output_text.annotation.added` |
| Anthropic | a `web_search_*` server tool (written as `web_search_20250305`) with `max_uses`, domains and `user_location`; `tool_choice` naming it, or `any` when it is the only tool | `server_tool_use` and `web_search_tool_result` blocks, or its `error_code` | `web_search_result_location` citations of text blocks, streamed as `citations_delta`; a cited span becomes a text block of its own |
| OpenAI Chat | `web_search_options` with `search_context_size` and `user_location` | none | `message.annotations` (`url_citation`), also in stream deltas |
| Gemini | a `google_search` tool | not read | not read |

A response's searches are `PartWebSearch` parts, each a `Search` with its `ID`, `Query`, `Sources` (`URL`, `Title`, `Snippet`, `PageAge`) and the provider's `Error` when it failed; a stream sends one whole in its `EventPartStart`. A text part's `Citations` bind it to sources: `Start` and `End` count Unicode code points from the start of the part, and `End` zero binds no span. Streams carry them as `EventCitation`. `Usage.WebSearches` counts the searches the provider bills, also on passthrough: Anthropic's `server_tool_use.web_search_requests`, else its searches, the `web_search_call` items of a Responses answer, Gemini's grounding, and what Chat vendors report, at least one for an answer with sources.

`Events` turns a complete `Response` into the events of a stream, and `StreamResponse` writes them in a dialect, for a gateway that answers a streaming client from a response it assembled itself. `CollectStream` does the reverse: it reads a whole stream of a dialect into its `Response`, searches and citations included, failing with the stream's `*Error` or `ErrTruncated`.

### Translate errors

`TranslateError` reads the upstream's error body and status into an `Error` with an `ErrorKind`, and renders it as the client's dialect expects, so its SDK retries rate limits and overloads correctly. `KindOf` and `StatusOf` map between statuses and kinds; overloaded is 529 for Anthropic clients. `Error.Code` is a machine-readable reason a client can act on, such as a gateway's `web_search_unsupported`. It is written as OpenAI's `error.code`, as a `code` member next to Anthropic's `error.type`, and as the `reason` of a `google.rpc.ErrorInfo` entry in Gemini's `error.details`; decoders read it back from the same places, so it crosses dialects.

Some providers report a failure in a body with status 200: an `error` object instead of an answer, or a Responses `status` of `failed`. `TranslateResponse` returns it as a `*loom.Error`, with the usage the body reports, so that a gateway can try another upstream. Between the same dialect it returns the body as well.

### Think on Claude

Claude models take different thinking settings, so the Anthropic encoder chooses by the model name, also one with a cloud platform's prefix. Name the upstream model in `Options.Model`.

| Model | Reasoning | Reasoning turned off |
| --- | --- | --- |
| Claude 4.5 and earlier, and names without `claude-` | `thinking` with `budget_tokens`; Opus 4.5 also gets `output_config.effort` | `disabled` |
| Claude 4.6, 4.7, 4.8, Opus 5, Sonnet 5, Haiku 5.5 | adaptive `thinking` with `output_config.effort` | `disabled` |
| Every other Claude model, unknown names included | adaptive `thinking` with `output_config.effort` | cannot be: effort `low`, reported as `disabled thinking` |

`minimal` becomes `low`, and `xhigh` becomes `high` on models without it. Adaptive thinking asks for `display: "summarized"`, since the newer models otherwise leave the text out. A JSON schema is sent as `output_config.format`. In the other direction, `output_config.effort` and `output_config.format` of a Messages request become the target's reasoning effort and output format; `TranslateRequest` turns `xhigh` and `max` into `high`, since many models of other vendors reject them.

### Realtime voice

The `realtime` package puts the realtime voice APIs behind one model: the Gemini Live API (`realtime.Gemini`), the OpenAI Realtime API (`realtime.OpenAI`), the Qwen-Omni realtime API of Alibaba Cloud Model Studio (`realtime.Qwen`) and its full-duplex Qwen-Audio-Live API (`realtime.QwenLive`), which is served on a workspace's own address. A `Dialect` returns the WebSocket URL and headers of a session and a `Codec` for it. The codec turns what the caller wants (the session's model, voice, instructions and tools, 16-bit PCM from the microphone, a text turn, a prompt such as a greeting, the answer to a tool call) into the provider's messages, and the provider's messages into `Event` values: ready, audio, input and output transcripts (deltas, then a final text), interruption, turn done, tool calls and their cancellation, normalized `Usage` with text, audio and cached tokens apart, or the time billed, resumption handles, go-away notices and errors. The input is resampled to the provider's rate with `Resampler`; speech comes back at 24 kHz. Gemini sessions resume with the last handle as `Config.Resume`; `Capabilities` says which providers can.

```go
d, _ := realtime.Lookup("gemini")
url, header, _ := d.Endpoint(realtime.Endpoint{Model: model, APIKey: key})
conn := dial(url, header)                       // any WebSocket client
codec, _ := d.NewCodec(realtime.Config{Model: model, Voice: "Kore", Tools: tools})
msgs, _ := codec.Setup()                         // send each as a text frame
for frame := range conn.Frames() {
	events, _ := codec.Decode(frame)
	// play KindAudio, show transcripts, run KindToolCall and answer with codec.ToolResult
}
```

Like the rest of loom it does no networking, retries or billing.

### Work with the model

`Dialect.DecodeRequest` and `EncodeRequest` give direct access to the dialect-neutral `Request`, for example to inspect tools, trim history or add a system prompt before encoding. `PairToolCalls` repairs a history so that every tool call is answered by the next user message, as Anthropic and Gemini require.

## How it works

`Peek` walks the top level of the body with an `encoding/json/v2` token decoder and skips every value it does not need, so its cost hardly grows with the conversation. `RewriteModel` splices the new model string into the original bytes at the member's offsets.

A translated request is decoded by the client's dialect into a `Request`: a system prompt, then alternating user and assistant `Message`s made of `Part`s (text, image, file, tool call, tool result, thinking, redacted thinking). Each dialect keeps the members it does not understand in `Extra`, which is reused only when encoding back to the same dialect, or for the members `Options.Passthrough` lists, and otherwise reported as lost. `PairToolCalls` then moves tool results to the front of the next user message in call order, drops duplicates, turns orphans into text and answers interrupted calls. The upstream's dialect encodes the result, merging consecutive messages of one role and fitting tool IDs, limits and reasoning budgets to its rules.

Streams are decoded into a small set of events: start, part start, text, thinking, signature, argument deltas, part stop, usage, stop and error. Each decoder is a state machine that turns the provider's chunks into those events, and each encoder turns them back into the client's events, opening and closing content blocks, numbering items and buffering what the target sends whole, such as Gemini function call arguments. A failure part way sends the client an error event in its own format before the stream ends.

Reasoning signatures are opaque and bound to the provider that issued them. When a signature travels through a client of another dialect, loom wraps it as `loom1:<origin>:<value>`, and unwraps it only when the history goes back to that origin. Gemini function calls without a Gemini signature use Gemini's documented skip value. Gemini calls carry no IDs, so loom derives stable ones from the call's position and name.

On an Apple M4, `Peek` reads a 2 KB request in 3.2 µs, a passthrough request takes 0.4 µs, naming the client's model in a passthrough Anthropic stream adds about 15% to copying it, translating a short Anthropic request to OpenAI takes 11 µs, and a short OpenAI stream translates to Anthropic events in 15 µs.

## What gets lost

Each translation keeps what both dialects can express. The rest is dropped and reported through `Options.Loss`, except where marked silent.

| Feature | Lost when translating to | Notes |
| --- | --- | --- |
| Thinking in the history | OpenAI Chat (`Dialect`) | Silent; `Compat` sends it as `reasoning_content` |
| Reasoning signatures | any other provider | Silent; kept in an envelope and restored when the history returns to the origin |
| Unsigned thinking | Gemini | Silent; Gemini only accepts its own signed thoughts |
| Gemini function call signatures | a Chat Completions client | Gemini's skip value is sent instead |
| Thinking with an unsigned tool loop | Claude 4.5 and earlier | Thinking is turned off: `thinking without signed history` |
| `temperature`, `top_p`, `top_k` | Claude 4.7 and later | `sampling`; silent for a value of 1 |
| `top_p` beside `temperature` | Claude 4.0 to 4.6 | `top_p with temperature`; silent when either is 1 |
| `temperature`, `top_k` with thinking | Claude 4.6 and earlier, other vendors' models | `sampling with thinking` |
| A `tool_choice` that forces a call | Claude Opus and Sonnet 5.5 and later, Fable and Mythos 5.1 and later | `forced tool`; it becomes `auto`, so ask for the tool in the prompt and check that it was called |
| Thinking with a forced tool | Claude 4.5 and earlier | `thinking with forced tool`; the tool stays forced |
| `top_k` | OpenAI Chat (`Dialect`), Responses | `top_k` |
| Stop sequences | Responses | `stop sequences` |
| JSON mode without a schema | Anthropic | `json mode` |
| Turning thinking off | Claude models that always think | `disabled thinking` |
| Audio input | Anthropic, Responses; formats other than WAV and MP3 also to OpenAI Chat | `audio input` |
| Content a decoder does not know, such as a `video_url` part or a `tool_search_call` item | any dialect | `<dialect> unsupported <kind>`; the custom tool calls of a Responses history are kept as function calls |
| Generated images | OpenAI Chat, Anthropic | `assistant image`; Responses gets an `image_generation_call` item |
| Generated files | every dialect but Gemini | `assistant file` |
| Tool calls the token limit cut | a Gemini client | `truncated tool call`; Gemini sends calls whole |
| Images or files in tool results | OpenAI Chat, Gemini | `tool result image`, `tool result file` |
| Image `detail` | every dialect but OpenAI | Silent |
| File IDs and file URLs | dialects without that source | `image file_id`, `file url` |
| `n`, `seed`, penalties, logprobs, `service_tier` and other provider members | any other dialect | `<dialect> <member>`; kept when `Options.Passthrough` lists them |
| Server and built-in tools other than web search (code execution, file search) | any other dialect | `<dialect> <member>` |
| Web search domain filters and search cap | OpenAI Chat | `web search domains`, `web search max uses` |
| Web search options | Gemini | `web search options`; Gemini's grounding metadata is not read |
| Forced web search | the Claude models that refuse a forced tool; Anthropic with thinking | `forced web search`, `forced web search with thinking`; the model chooses whether to search |
| `previous_response_id`, `conversation`, item references | any other dialect | Fails with `ErrStateful` |

## API at a glance

| Task | API |
| --- | --- |
| Inspect a request | `Peek`, `Info`, `RewriteModel` |
| Name the client's model in a response | `Options.Model`, `RewriteResponseModel`, `ModelRewriter` |
| Translate | `TranslateRequest`, `EncodeRequest`, `TranslateResponse`, `TranslateStream`, `TranslateError` |
| Configure | `Options`, `Strict`, `Options.Lose`, `Options.LoseExtra`, `Options.Passthrough` |
| Choose a dialect | `openai.Dialect`, `openai.Compat`, `responses.Dialect`, `anthropic.Dialect`, `gemini.Dialect`, `Same` |
| Implement a dialect | `Dialect`, `StreamDecoder`, `StreamEncoder`, `Event`, `EventKind` |
| Model a conversation | `Request`, `Message`, `Part`, `PartKind`, `Media`, `ToolCall`, `ToolResult`, `Tool`, `ToolChoice`, `Reasoning`, `Format`, `Extra` |
| Search the web | `WebSearch`, `Location`, `Search`, `Source`, `Citation`, `PartWebSearch`, `EventCitation`, `Usage.WebSearches` |
| Model an answer | `Response`, `StopReason`, `Usage`, `Summary`, `Options.Summary` |
| Replay an answer as a stream, or read one whole | `Events`, `StreamResponse`, `CollectStream` |
| Carry signatures | `Signature`, `ParseSignature` |
| Repair tool histories | `PairToolCalls`, `InterruptedResult` |
| Map errors | `Error`, `ErrorKind`, `KindOf`, `StatusOf` |
| Realtime voice | `realtime.Dialect`, `realtime.Gemini`, `realtime.OpenAI`, `realtime.Qwen`, `realtime.QwenLive`, `realtime.Lookup`, `realtime.Codec`, `realtime.Config`, `realtime.Event`, `realtime.Usage`, `realtime.Resampler` |
| Compare errors | `ErrMalformed`, `ErrStateful`, `ErrLossy`, `LossError`, `Malformed` |

## Development

`make check` checks formatting and module metadata, vets, runs shuffled race tests, enforces 90% statement coverage and runs the examples. Golden files in `testdata/golden` hold the translation of each dialect's request, response and stream fixture into every other dialect; run `go test -run Golden -update` to regenerate them after a deliberate change and review the diff. The fixtures follow the providers' public API documentation. Fuzz tests cover the request, response and stream decoders, and `make bench` measures `Peek`, passthrough and stream translation.

## Versioning

loom follows [semantic versioning](https://semver.org/). Minor releases before v1.0 may change the API. Changes are listed in the [changelog](CHANGELOG.md).

## Contributing

Questions, bug reports and pull requests are welcome. See the [contributing guide](https://github.com/luminyra/.github/blob/main/CONTRIBUTING.md) and [security policy](https://github.com/luminyra/.github/blob/main/SECURITY.md).

loom is released under the [MIT License](LICENSE).
