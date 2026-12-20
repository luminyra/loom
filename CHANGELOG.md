# Changelog

All notable changes to this project are documented in this file. The format
is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
