# Changelog

All notable changes to this project are documented in this file. The format
is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.9.0] - 2027-01-02

Released as `v0.9.0`.

### Added

- `realtime.QwenLive`, the dialect `qwen-live`: the full-duplex Qwen-Audio-Live API of Alibaba Cloud Model Studio, with `qwen-audio-4-live`. The codec finds the model's turns in its continuous stream of audio and passes on speech alone. `Endpoint.BaseURL` is required.
- `realtime.Usage.Billed` is the time of a session, for a provider that bills it instead of tokens.

### Fixed

- On Qwen, `realtime` counts audio tokens as audio: it read the names of the OpenAI usage details alone. It drops the audio of a response that the caller spoke over, and a pause of the input ends the caller's turn.

## [0.8.0] - 2026-12-31

Released as `v0.8.0`.

### Added

- `Usage.OtherCalls` counts what a provider bills beside tokens and web searches: hosted tools of the Responses API such as image generation, code interpreter and file search, Google Maps grounding, and runs of another model such as Anthropic's advisor. `Usage.ServiceTier` names the tier that served the request, with `fast` for Anthropic's fast mode.
- `Usage.WebSearches` counts the searches of Gemini's grounding, of Kimi's `$web_search`, and of Chat Completions providers that report a count, list sources or cite web pages.
- `Response.Unseen` and `UnseenCounter`, which the stream decoders implement, count output that has no neutral form: further choices, the input of custom tools and the code of hosted ones. It lets a gateway estimate an answer that broke off.

### Changed

- A request whose objects and arrays nest deeper than 200 levels is malformed, for `Peek` and every `DecodeRequest`.
- `Peek` reports the largest output limit of a body that sets several, not the last.
- The tokens of Anthropic compactions count in the usage of their response.

### Fixed

- Decoding a request and `PairToolCalls` take time and memory in proportion to its size, also with many tool calls and results, nested tool results and nested Gemini schemas.

## [0.7.2] - 2026-12-29

Released as `v0.7.2`.

### Dependencies

- [`loom`](https://github.com/luminyra/loom/compare/v0.7.1...v0.7.2) updates its Go module dependencies, including `trans/sse v0.3.1`.

## [0.7.1] - 2026-12-22

Released as `v0.7.1`.

### Added

- `anthropic.AcceptsForcedTool` tells whether a model takes a `tool_choice` that forces a call.

### Fixed

- Requests translated to Claude no longer carry settings that the model answers with status 400. `temperature`, `top_p` and `top_k` are left out for Claude 4.7 and later, and a forced `tool_choice` becomes `auto` for Opus and Sonnet 5.5 and later and Fable and Mythos 5.1 and later. Claude 4.0 to 4.6 get `temperature` without `top_p`, and Claude 4.5 and earlier do not think when a tool is forced. `Options.Loss` is told, as `sampling`, `forced tool`, `forced web search`, `top_p with temperature` and `thinking with forced tool`.
- OpenAI's 12-hour cache writes count as `CacheWrite1h` instead of `CacheWrite5m`, so that they can be charged their own rate, twice that of 30-minute writes.

## [0.7.0] - 2026-12-22

Released as `v0.7.0`.

### Added

- The Anthropic encoder chooses the thinking settings by the model name. Claude 4.6 and later, and Claude models it does not know, get adaptive thinking with `output_config.effort`; earlier ones and other vendors' models keep the token budget. Claude 4.7 and later rejected every request with a reasoning effort before. On models that always think, turning thinking off becomes effort `low` and is reported as `disabled thinking`.
- `output_config.effort` and `output_config.format` of a Messages request translate to the other dialects. An upstream used to get the effort `medium` whatever the client set. `xhigh` and `max` become `high`, the most that other vendors' models generally take.
- Audio input translates between Chat Completions and Gemini, and is reported as lost elsewhere.
- Images a Gemini model generates reach Responses clients as `image_generation_call` items, and `CollectStream`, `Events` and `StreamResponse` keep them. `Event.Media` carries them in a stream.
- `Options.Loss` is told about content that a request decoder does not know, as `<dialect> unsupported <kind>`, and about generated images and files that the client's dialect cannot carry. They were dropped silently.

### Changed

- A response body that reports a failure under a success status, such as an `error` object instead of choices or a Responses `status` of `failed`, now returns a `*loom.Error` with the usage it reports, from `TranslateResponse`, `DecodeResponse` and `ResponseUsage`. Before, it became an empty, successful answer. Between the same dialect the body is returned with the error.
- JSON schemas are sent to Anthropic as `output_config.format`. The deprecated `output_format` needs a beta header.
- An event of a stream may be up to 64 MiB instead of 8 MiB, so that a generated image does not break the stream.
- `Reasoning.Budget` gives the efforts `xhigh` and `max` the budget of `high`, not the smaller one of `medium`.
- `anthropic.Block.Citations` has the type `Citations`, a `[]Citation`.

### Fixed

- Anthropic cache writes with a one-hour lifetime stay so when `message_delta` repeats their total. Streams counted them as five-minute writes, which are cheaper.
- Cache writes that the Responses API reports count as `CacheWrite5m`, not as plain input.
- Reasoning tokens that xAI reports beside the completion tokens count in `Output`.
- A Responses stream whose last event holds an item of unknown shape, such as a `tool_search_call`, keeps its usage and no longer ends with a second, failed event. A request with such an item is translated without it instead of rejected.
- Messages requests with document `citations` settings or `search_result` blocks are translated instead of rejected. A search result becomes text.
- Chat Completions streams keep parallel tool calls apart when a provider sends them all at one index, interleaves them or repeats their IDs.
- A turn with tool calls stops with `StopToolUse` also when the provider says `stop`, or when the last event of a Responses stream leaves the output out. The latter's web searches are counted.
- Gemini tool and response schemas become JSON Schema, with types in lower case, and `thinkingLevel` is read in upper case.
- Custom tool calls in a Responses history, such as Codex's `apply_patch`, are kept as function calls.
- An error nested in a Responses `error` event keeps its message and kind.
- A tool call that the token limit cut no longer reaches Gemini clients as a call without arguments.

## [0.6.1] - 2026-12-20

Released as `v0.6.1`.

### Fixed

- A same-dialect Chat Completions stream holds back the usage-only chunk the client did not ask for by parsing the chunk's top-level `choices`, not by matching the bytes `"choices":[]`. An upstream that spaced its JSON differently leaked the chunk to clients that read `choices[0]`.
- `realtime`: Gemini reports the usage of an interrupted turn with the interruption, before `KindInterrupted`. Before, the next turn's usage report replaced it, so an interrupted turn that never completed was not billed.
- `realtime`: OpenAI and Qwen input audio tokens are never negative when the upstream's cached count exceeds its details.
- Stream encoders encode an `EventError` without `Err` as a server error instead of panicking.
- The Chat Completions stream encoder drops argument deltas for a tool call that was never opened, instead of attaching them to the first call.
- `CollectStream` joins text deltas with a builder, so long streams no longer take quadratic time.
- The README handler example limits the request body and checks the read error.

## [0.6.0] - 2026-12-19

Released as `v0.6.0`.

### Fixed

- Thinking turned off (`Reasoning.Disabled`, from Chat's or Responses' `reasoning_effort: "none"`) is encoded as effort `"none"` for Chat Completions and Responses. Before, it was left out, so a reasoning model such as DeepSeek thought at its default effort and could spend the whole output budget on thinking.

### Added

- `Options.Passthrough` lists top-level request members that a request translated to another dialect keeps: a member the source dialect left in `Extra`, such as Volcengine's `thinking` or DashScope's `enable_thinking`, is written to the target body as it came when the encoded body has no member of that name, and is not reported as lost. `EncodeRequest` encodes a decoded `Request` the same way. A same-dialect request still passes through byte for byte.
- `Error.Code` is a machine-readable reason, rendered as OpenAI's `error.code`, a `code` member beside Anthropic's `error.type`, and the `reason` of a Gemini `google.rpc.ErrorInfo` detail, and read back from them. OpenAI's string `error.code` now also fills `Code`, so it crosses to other dialects.

## [0.5.0] - 2026-12-19

Released as `v0.5.0`.

### Added

- Web search translates between dialects. `Request.WebSearch` (`WebSearch`, `Location`) reads and writes Responses' `web_search` tool, Chat Completions' `web_search_options`, Anthropic's `web_search` server tool and Gemini's `google_search` tool, with forced search, the search cap, domain filters, location and context size where the dialect has them. A response's searches are `PartWebSearch` parts (`Search`, `Source`), and a text part's `Citations` (`Citation`, in code points of the part) carry Responses' `url_citation` annotations, Anthropic's `web_search_result_location` citations and Chat Completions' `message.annotations`, in responses and streams (`EventCitation`). `Usage.WebSearches` counts the billed searches, also on passthrough. `Events` and `StreamResponse` replay a complete response as a stream, and `CollectStream` reads a whole stream back into its response.

### Changed

- The web search tool of a Responses, Anthropic or Gemini request no longer stays in `Extra` with the other server tools, and an Anthropic `server_tool_use` of `web_search` in a history decodes as a `PartWebSearch` instead of a tool call. A request translated to another dialect now sends that dialect's web search instead of dropping it.

## [0.4.0] - 2026-12-18

Released as `v0.4.0`.

### Added

- The `realtime` package translates the realtime voice APIs of Gemini Live, OpenAI Realtime and Qwen-Omni realtime (DashScope) to one model: `Dialect.Endpoint` names a session's URL and headers, and a `Codec` encodes the setup, audio, text turns, prompts and tool results and decodes the providers' messages into `Event` values with normalized `Usage`, transcripts, tool calls, interruption and Gemini's resumption handles. `Resampler` converts PCM16 between rates.

## [0.3.0] - 2026-12-15

Released as `v0.3.0`.

- Accept a Chat Completions finish_reason without a trailing sentinel. Classify in-stream errors and send an error event on premature EOF, including passthrough.

- Report truncated streams and upstream errors, suppress successful terminators after errors, and close Anthropic blocks in index order.

## [0.2.0] - 2026-12-15

Released as `v0.2.0`.

### Added

- `Options.Summary` receives a `Summary` of the upstream's answer from `TranslateResponse` and `TranslateStream`: its response ID, model, normalized `Stop` and the provider's raw stop value in `RawStop`, and its usage, for OpenTelemetry's `gen_ai.response.*` attributes. `Response` and `Event` carry the raw value in `RawStop`, set by every dialect's decoders.

## [0.1.0] - 2026-12-14

Released as `v0.1.0`.

### Added

- `Peek` reads the model, stream flag, token limit and stateful markers of a request body without decoding it, and `RewriteModel` replaces the model in place.
- `TranslateRequest`, `TranslateResponse`, `TranslateStream` and `TranslateError` convert bodies between dialects and pass same-dialect traffic through with only the model rewritten. Responses and streams report normalized `Usage` with separate cache read and cache write buckets.
- Dialects for OpenAI Chat Completions (`openai.Dialect` and `openai.Compat`), the OpenAI Responses API (`responses.Dialect`), the Anthropic Messages API (`anthropic.Dialect`) and the Gemini API (`gemini.Dialect`), covering text, images, documents, tools, reasoning, structured output and streaming.
- The dialect-neutral `Request`, `Response`, `Message` and `Part` model, with `Signature` envelopes that carry reasoning signatures back to the provider that issued them.
- `PairToolCalls` repairs tool call histories for providers that require every call to be answered by the next user turn.
- `Options.Loss` reports features the target dialect cannot express, `Strict` rejects them with `ErrLossy`, and stateful Responses requests fail with `ErrStateful`.
- `Error`, `ErrorKind`, `KindOf` and `StatusOf` map provider error bodies and status codes between dialects.
- `Options.Model` is honored on passthrough: `TranslateResponse` and `TranslateStream` name the client's model in same-dialect responses and stream events (OpenAI Chat `model`, Responses `response.model`, Anthropic `message_start`, Gemini `modelVersion`), splicing only that member. `RewriteResponseModel` and the `ModelRewriter` interface expose the rewrite.
