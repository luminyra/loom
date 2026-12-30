package openai

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/loom/internal/wire"
)

// DecodeResponse parses a Chat Completions response body. Only the first
// choice is kept. A body that reports an error instead of an answer, as some
// providers send with status 200, fails with that *loom.Error, beside a
// response with what else the body reports, such as its usage.
func (Chat) DecodeResponse(body []byte) (*loom.Response, error) {
	var w Completion
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	r := &loom.Response{ID: w.ID, Model: w.Model, Created: w.Created, Usage: decodeUsage(w.Usage, w.ServiceTier)}
	r.Usage.WebSearches = max(r.Usage.WebSearches, countSearches(w.Sources, w.Choices))
	if len(w.Choices) == 0 {
		if jsonx.HasError(w.Error) {
			return r, DecodeError(0, body)
		}
		r.Stop = loom.StopEnd
		return r, nil
	}
	ch := w.Choices[0]
	m := ch.Message
	for i, c := range w.Choices {
		m := c.Message
		if i > 0 {
			r.Unseen += len(m.Refusal) + len(m.ReasoningContent) + len(m.Reasoning) + len(m.Content.Text)
			for _, p := range m.Content.Parts {
				r.Unseen += len(p.Text) + len(p.Refusal)
			}
		}
		r.Unseen += unseenCalls(m.ToolCalls, i > 0)
	}
	if t := m.ReasoningContent + m.Reasoning; t != "" {
		r.Parts = append(r.Parts, loom.Part{Kind: loom.PartThinking, Text: t})
	}
	r.Parts = append(r.Parts, citeParts(decodeContent(m.Content, nil), m.Annotations)...)
	if m.Refusal != "" {
		r.Parts = append(r.Parts, loom.Text(m.Refusal))
	}
	for _, c := range m.ToolCalls {
		r.Parts = append(r.Parts, loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: c.ID, Name: c.Function.Name, Args: wire.ParseArgs(c.Function.Arguments)}})
	}
	r.Stop, r.RawStop = decodeFinish(ch.FinishReason, len(m.ToolCalls) > 0), ch.FinishReason
	if m.Refusal != "" && r.Stop == loom.StopEnd {
		r.Stop = loom.StopRefusal
	}
	return r, nil
}

// decodeFinish reads a finish_reason. A turn with tool calls ends for them
// also when the provider says "stop", as OpenAI does for a forced function.
func decodeFinish(s string, called bool) loom.StopReason {
	switch s {
	case "length":
		return loom.StopMaxTokens
	case "tool_calls", "function_call":
		return loom.StopToolUse
	case "content_filter":
		return loom.StopContentFilter
	}
	if called {
		return loom.StopToolUse
	}
	return loom.StopEnd
}

func encodeFinish(s loom.StopReason) string {
	switch s {
	case loom.StopMaxTokens:
		return "length"
	case loom.StopToolUse:
		return "tool_calls"
	case loom.StopContentFilter:
		return "content_filter"
	}
	return "stop"
}

// unseenCalls counts the output in tool calls that no part or event carries:
// the input of custom tools and, for a choice that is left out, all of it.
func unseenCalls(calls []ToolCall, all bool) int {
	n := 0
	for _, c := range calls {
		if c.Custom != nil {
			n += len(c.Custom.Input)
		}
		if all {
			n += len(c.Function.Arguments)
		}
	}
	return n
}

// builtinSearch is the function through which Kimi searches the web, and
// which it bills for each call.
const builtinSearch = "$web_search"

// countSearches counts the web searches an answer shows: the calls of Kimi's
// builtin, or one when it lists or cites what was found, since the providers
// that do so do not count.
func countSearches(s Sources, choices []Choice) int64 {
	var n int64
	cited := s.any()
	for _, c := range choices {
		n += builtinSearches(c.Message.ToolCalls)
		cited = cited || citesWeb(c.Message.Annotations)
	}
	if n == 0 && cited {
		return 1
	}
	return n
}

func builtinSearches(calls []ToolCall) int64 {
	var n int64
	for _, c := range calls {
		if c.Function.Name == builtinSearch {
			n++
		}
	}
	return n
}

func citesWeb(as []Annotation) bool {
	return slices.ContainsFunc(as, func(a Annotation) bool { return a.Type == "url_citation" })
}

// decodeUsage reads the usage of an answer that names its service tier.
func decodeUsage(u *Usage, tier string) loom.Usage {
	if u == nil {
		return loom.Usage{}
	}
	out := loom.Usage{Input: u.PromptTokens, Output: u.CompletionTokens, ServiceTier: tier}
	if p := u.Plugins; p != nil {
		out.WebSearches = max(0, p.Search.Count)
	}
	out.WebSearches = max(out.WebSearches, u.NumSearchQueries)
	if d := u.PromptTokensDetails; d != nil {
		out.CacheRead = d.CachedTokens
		out.CacheWrite5m = d.CacheWriteTokens
		out.Input = max(0, out.Input-d.CachedTokens-d.CacheWriteTokens)
	}
	if d := u.CompletionTokensDetails; d != nil {
		out.Reasoning = d.ReasoningTokens
		// xAI counts reasoning apart from the completion, though in the total.
		if sum := u.PromptTokens + u.CompletionTokens; d.ReasoningTokens > 0 && u.TotalTokens == sum+d.ReasoningTokens {
			out.Output += d.ReasoningTokens
		}
	}
	return out
}

func encodeUsage(u loom.Usage) *Usage {
	out := &Usage{
		PromptTokens:        u.TotalInput(),
		CompletionTokens:    u.Output,
		TotalTokens:         u.Total(),
		PromptTokensDetails: &PromptDetails{CachedTokens: u.CacheRead},
	}
	if u.Reasoning > 0 {
		out.CompletionTokensDetails = &OutputDetails{ReasoningTokens: u.Reasoning}
	}
	return out
}

// EncodeResponse renders resp as a Chat Completions response body. Thinking
// becomes the message's reasoning_content.
func (Chat) EncodeResponse(r *loom.Response, opts *loom.Options) ([]byte, error) {
	m := Message{Role: "assistant"}
	var text strings.Builder
	base := 0
	for _, p := range r.Parts {
		switch p.Kind {
		case loom.PartText:
			text.WriteString(p.Text)
			for _, c := range p.Citations {
				m.Annotations = append(m.Annotations, encodeAnnotation(c, base))
			}
			base += wire.RuneLen(p.Text)
		case loom.PartThinking:
			m.ReasoningContent += p.Text
		case loom.PartToolCall:
			m.ToolCalls = append(m.ToolCalls, ToolCall{ID: p.ToolCall.ID, Type: "function", Function: FunctionCall{Name: p.ToolCall.Name, Arguments: wire.ArgsString(p.ToolCall.Args)}})
		case loom.PartImage, loom.PartFile:
			if err := opts.Lose("assistant " + p.Kind.String()); err != nil {
				return nil, err
			}
		}
	}
	m.Content.Text = text.String()
	if r.Stop == loom.StopRefusal {
		m.Annotations = nil
		m.Refusal, m.Content.Text = m.Content.Text, ""
	}
	w := Completion{
		ID:      chatID(r.ID),
		Object:  "chat.completion",
		Created: created(r.Created),
		Model:   opts.ModelOr(r.Model),
		Choices: []Choice{{Message: m, FinishReason: encodeFinish(r.Stop)}},
		Usage:   encodeUsage(r.Usage),
	}
	return wire.Marshal(&w)
}

func chatID(id string) string {
	if id == "" {
		return wire.ID("chatcmpl-", time.Now().String())
	}
	return id
}

func created(t int64) int64 {
	if t == 0 {
		return time.Now().Unix()
	}
	return t
}

// ResponseUsage reads the usage of a response body, and its error as
// DecodeResponse does.
func (Chat) ResponseUsage(body []byte) (loom.Usage, error) {
	var w struct {
		Usage   *Usage         `json:"usage"`
		Choices jsontext.Value `json:"choices"`
		Error   jsontext.Value `json:"error"`
		Tier    jsontext.Value `json:"service_tier"`
		Sources
	}
	if err := json.Unmarshal(body, &w); err != nil {
		return loom.Usage{}, loom.Malformed(err)
	}
	var tier string
	_ = json.Unmarshal(w.Tier, &tier)
	if jsonx.HasError(w.Error) && jsonx.IsEmpty(w.Choices) {
		return decodeUsage(w.Usage, tier), DecodeError(0, body)
	}
	u := decodeUsage(w.Usage, tier)
	var choices []Choice
	_ = json.Unmarshal(w.Choices, &choices)
	u.WebSearches = max(u.WebSearches, countSearches(w.Sources, choices))
	return u, nil
}

var errorTypes = map[loom.ErrorKind]string{
	loom.ErrorServer:         "server_error",
	loom.ErrorInvalidRequest: "invalid_request_error",
	loom.ErrorAuthentication: "authentication_error",
	loom.ErrorPermission:     "permission_error",
	loom.ErrorNotFound:       "not_found_error",
	loom.ErrorTooLarge:       "invalid_request_error",
	loom.ErrorRateLimit:      "rate_limit_error",
	loom.ErrorOverloaded:     "server_error",
	loom.ErrorTimeout:        "timeout",
}

// DecodeError parses an error response.
func (Chat) DecodeError(status int, body []byte) *loom.Error { return DecodeError(status, body) }

// EncodeError renders an error response.
func (Chat) EncodeError(e *loom.Error) (int, []byte) { return EncodeError(e) }

// DecodeError parses an OpenAI-style error body, shared by Chat Completions
// and Responses.
func DecodeError(status int, body []byte) *loom.Error {
	e := &loom.Error{Status: status, Kind: loom.KindOf(status)}
	var w ErrorResponse
	if json.Unmarshal(body, &w) != nil || w.Error.Message == "" {
		e.Message = strings.TrimSpace(string(body))
		if e.Message == "" {
			e.Message = http.StatusText(status)
		}
		return e
	}
	return decodeErrorBody(status, w.Error)
}

func decodeErrorBody(status int, body ErrorBody) *loom.Error {
	e := &loom.Error{Status: status, Kind: loom.KindOf(status), Message: body.Message, Type: body.Type}
	var code string
	if json.Unmarshal(body.Code, &code) == nil && code != "" {
		e.Type, e.Code = code, code
	}
	if status == 0 {
		switch body.Type {
		case "invalid_request_error", "invalid_prompt":
			e.Kind = loom.ErrorInvalidRequest
		case "authentication_error":
			e.Kind = loom.ErrorAuthentication
		case "permission_error":
			e.Kind = loom.ErrorPermission
		case "not_found_error":
			e.Kind = loom.ErrorNotFound
		case "rate_limit_error":
			e.Kind = loom.ErrorRateLimit
		case "overloaded_error":
			e.Kind = loom.ErrorOverloaded
		case "timeout":
			e.Kind = loom.ErrorTimeout
		}
		// OpenRouter puts the HTTP status in the code.
		var n int
		if e.Kind == loom.ErrorServer && json.Unmarshal(body.Code, &n) == nil && n >= 400 {
			e.Kind = loom.KindOf(n)
		}
	}
	switch e.Type {
	case "insufficient_quota", "rate_limit_exceeded":
		e.Kind = loom.ErrorRateLimit
	case "context_length_exceeded":
		e.Kind = loom.ErrorInvalidRequest
	}
	return e
}

// EncodeError renders an OpenAI-style error body.
func EncodeError(e *loom.Error) (int, []byte) {
	b, _ := wire.Marshal(ErrorResponse{Error: errorBody(e)})
	return loom.StatusOf(e.Kind), b
}

func errorBody(e *loom.Error) ErrorBody {
	b := ErrorBody{Message: e.Message, Type: errorTypes[e.Kind]}
	if e.Code != "" {
		b.Code, _ = wire.Marshal(e.Code)
	}
	return b
}

// citeParts binds the url_citation annotations of a message, whose offsets
// count from the start of its content, to the text parts of that content.
func citeParts(parts []loom.Part, annotations []Annotation) []loom.Part {
	if len(annotations) == 0 {
		return parts
	}
	last := -1
	for i := range parts {
		if parts[i].Kind == loom.PartText {
			last = i
		}
	}
	if last < 0 {
		return parts
	}
	for _, a := range annotations {
		if a.Type != "url_citation" || a.URLCitation == nil {
			continue
		}
		u := a.URLCitation
		c := loom.Citation{URL: u.URL, Title: u.Title, Start: u.StartIndex, End: u.EndIndex}
		target, base := last, 0
		for i := range parts {
			if parts[i].Kind != loom.PartText {
				continue
			}
			n := wire.RuneLen(parts[i].Text)
			if c.End == 0 || c.Start < base+n || i == last {
				target = i
				break
			}
			base += n
		}
		if c.End > 0 {
			c.Start, c.End = max(0, c.Start-base), max(0, c.End-base)
		}
		parts[target].Citations = append(parts[target].Citations, c)
	}
	return parts
}

// encodeAnnotation renders a citation of a text part that starts base code
// points into the content.
func encodeAnnotation(c loom.Citation, base int) Annotation {
	if c.End == 0 {
		base = 0
	}
	return Annotation{Type: "url_citation", URLCitation: &URLCitation{StartIndex: c.Start + base, EndIndex: c.End + base, URL: c.URL, Title: c.Title}}
}
