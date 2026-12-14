// Package loom translates LLM API traffic between provider dialects.
//
// loom is a pure format layer for an AI gateway. It reads and writes the
// request, response, stream and error bodies of four wire formats, each in
// its own sub-package:
//
//   - [github.com/luminyra/loom/openai]: OpenAI Chat Completions, as Dialect
//     for the official API and Compat for compatible providers.
//   - [github.com/luminyra/loom/responses]: the OpenAI Responses API.
//   - [github.com/luminyra/loom/anthropic]: the Anthropic Messages API.
//   - [github.com/luminyra/loom/gemini]: the Gemini generateContent API.
//
// It does no networking, routing, authentication or billing. A gateway
// reads the client's body, calls [Peek] to learn the model and whether the
// call streams, picks an upstream, and calls [TranslateRequest]. It then
// passes the upstream's answer through [TranslateResponse],
// [TranslateStream] or [TranslateError], which also report the normalized
// [Usage] to bill and, through [Options.Summary], the upstream's response
// ID, model and stop reason to trace.
//
// When client and upstream speak the same dialect, the body passes through
// untouched apart from the model name, so provider features loom does not
// model keep working. Otherwise the body is decoded into the
// dialect-neutral [Request] or [Response], adjusted with [PairToolCalls] and
// encoded for the other side. A feature the target cannot express is
// reported through [Options.Loss]; [Strict] turns such losses into errors
// that wrap [ErrLossy]. Requests that depend on state kept by the provider,
// such as a Responses previous_response_id, fail with [ErrStateful].
//
// Reasoning signatures cannot be verified by another provider. loom keeps
// them as an opaque [Signature] and wraps a foreign one in an envelope when
// it travels through a client of another dialect, so it can be sent back to
// the provider that issued it.
package loom
