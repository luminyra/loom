// Package anthropic is the Anthropic Messages dialect of loom
// (POST /v1/messages), as spoken by Claude Code and the Anthropic SDKs.
//
// Requests for Anthropic get the shape it insists on: consecutive messages
// of one role are merged, tool results lead their message, max_tokens is
// always set and exceeds the thinking budget, and tool IDs use only the
// characters it accepts. Thinking blocks go upstream only with an Anthropic
// signature. Server tools such as web search have no neutral form; they
// survive only between Anthropic clients and Anthropic upstreams.
package anthropic

import "github.com/luminyra/loom"

const name = "anthropic"

// Messages is the Messages dialect. Use [Dialect].
type Messages struct{}

// Dialect speaks Anthropic Messages.
var Dialect loom.Dialect = Messages{}

// Name returns "anthropic".
func (Messages) Name() string { return name }
