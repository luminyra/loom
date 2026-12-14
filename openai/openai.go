// Package openai is the OpenAI Chat Completions dialect of loom
// (POST /v1/chat/completions), also spoken by most OpenAI-compatible
// providers.
//
// [Dialect] targets OpenAI itself: it sends max_completion_tokens and drops
// thinking from the conversation history. [Compat] targets compatible
// providers such as DeepSeek, Qwen, OpenRouter and vLLM: it sends
// max_tokens and top_k, and returns earlier thinking as reasoning_content.
// Both have the name "openai", so requests between them pass through
// unchanged. Both decode reasoning_content and reasoning deltas as thinking
// and encode thinking for clients as reasoning_content.
package openai

import "github.com/luminyra/loom"

const name = "openai"

// Chat is the Chat Completions dialect. Use [Dialect] or [Compat].
type Chat struct {
	// Compat selects the conventions of OpenAI-compatible providers.
	Compat bool
}

var (
	// Dialect speaks Chat Completions to OpenAI.
	Dialect loom.Dialect = Chat{}
	// Compat speaks Chat Completions to OpenAI-compatible providers.
	Compat loom.Dialect = Chat{Compat: true}
)

// Name returns "openai".
func (Chat) Name() string { return name }
