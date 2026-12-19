package openai

import (
	"encoding/json/v2"
	"net/http"
	"strings"
	"time"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/wire"
)

// DecodeResponse parses a Chat Completions response body. Only the first
// choice is kept.
func (Chat) DecodeResponse(body []byte) (*loom.Response, error) {
	var w Completion
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	r := &loom.Response{ID: w.ID, Model: w.Model, Created: w.Created, Usage: decodeUsage(w.Usage)}
	if len(w.Choices) == 0 {
		r.Stop = loom.StopEnd
		return r, nil
	}
	ch := w.Choices[0]
	m := ch.Message
	if t := m.ReasoningContent + m.Reasoning; t != "" {
		r.Parts = append(r.Parts, loom.Part{Kind: loom.PartThinking, Text: t})
	}
	r.Parts = append(r.Parts, citeParts(decodeContent(m.Content), m.Annotations)...)
	if m.Refusal != "" {
		r.Parts = append(r.Parts, loom.Text(m.Refusal))
	}
	for _, c := range m.ToolCalls {
		r.Parts = append(r.Parts, loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: c.ID, Name: c.Function.Name, Args: wire.ParseArgs(c.Function.Arguments)}})
	}
	r.Stop, r.RawStop = decodeFinish(ch.FinishReason), ch.FinishReason
	if m.Refusal != "" && r.Stop == loom.StopEnd {
		r.Stop = loom.StopRefusal
	}
	return r, nil
}

func decodeFinish(s string) loom.StopReason {
	switch s {
	case "length":
		return loom.StopMaxTokens
	case "tool_calls", "function_call":
		return loom.StopToolUse
	case "content_filter":
		return loom.StopContentFilter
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

func decodeUsage(u *Usage) loom.Usage {
	if u == nil {
		return loom.Usage{}
	}
	out := loom.Usage{Input: u.PromptTokens, Output: u.CompletionTokens}
	if d := u.PromptTokensDetails; d != nil {
		out.CacheRead = d.CachedTokens
		out.CacheWrite5m = d.CacheWriteTokens
		out.Input = max(0, out.Input-d.CachedTokens-d.CacheWriteTokens)
	}
	if d := u.CompletionTokensDetails; d != nil {
		out.Reasoning = d.ReasoningTokens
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

// ResponseUsage reads the usage of a response body.
func (Chat) ResponseUsage(body []byte) (loom.Usage, error) {
	var w struct {
		Usage *Usage `json:"usage"`
	}
	if err := json.Unmarshal(body, &w); err != nil {
		return loom.Usage{}, loom.Malformed(err)
	}
	return decodeUsage(w.Usage), nil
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
