package anthropic

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"net/http"
	"strings"
	"time"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/loom/internal/wire"
)

// DecodeResponse parses a Messages response body. A body that reports an
// error instead fails with that *loom.Error.
func (d Messages) DecodeResponse(body []byte) (*loom.Response, error) {
	var w Response
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	if len(w.Content) == 0 {
		if u, err := d.ResponseUsage(body); err != nil {
			return &loom.Response{ID: w.ID, Model: w.Model, Usage: u}, err
		}
	}
	r := &loom.Response{ID: w.ID, Model: w.Model, Parts: decodeBlocks(w.Content, nil), Usage: decodeUsage(w.Usage)}
	if r.Usage.WebSearches == 0 {
		for _, p := range r.Parts {
			if p.Kind == loom.PartWebSearch {
				r.Usage.WebSearches++
			}
		}
	}
	r.Stop, r.StopSequence = decodeStop(w.StopReason, w.StopSequence)
	if w.StopReason != nil {
		r.RawStop = *w.StopReason
	}
	return r, nil
}

func decodeStop(reason, seq *string) (loom.StopReason, string) {
	s := ""
	if seq != nil {
		s = *seq
	}
	if reason == nil {
		return loom.StopEnd, s
	}
	switch *reason {
	case "max_tokens", "model_context_window_exceeded":
		return loom.StopMaxTokens, s
	case "stop_sequence":
		return loom.StopSequence, s
	case "tool_use":
		return loom.StopToolUse, s
	case "refusal":
		return loom.StopRefusal, s
	case "pause_turn":
		return loom.StopPause, s
	}
	return loom.StopEnd, s
}

func encodeStop(s loom.StopReason) string {
	switch s {
	case loom.StopMaxTokens:
		return "max_tokens"
	case loom.StopSequence:
		return "stop_sequence"
	case loom.StopToolUse:
		return "tool_use"
	case loom.StopRefusal, loom.StopContentFilter:
		return "refusal"
	case loom.StopPause:
		return "pause_turn"
	}
	return "end_turn"
}

// decodeUsage reads the usage of a whole response.
func decodeUsage(u Usage) loom.Usage { return withIterations(messageUsage(u), u.Iterations) }

// withIterations adds the model runs that the counts of the response leave
// out: compactions, which cost what the response's model does, and as other
// calls those of other models.
func withIterations(out loom.Usage, runs []Iteration) loom.Usage {
	for _, r := range runs {
		switch r.Type {
		case "message":
		case "compaction":
			c := messageUsage(Usage{InputTokens: r.InputTokens, CacheCreationInputTokens: r.CacheCreationInputTokens,
				CacheReadInputTokens: r.CacheReadInputTokens, CacheCreation: r.CacheCreation, OutputTokens: r.OutputTokens})
			out.Input += c.Input
			out.CacheRead += c.CacheRead
			out.CacheWrite5m += c.CacheWrite5m
			out.CacheWrite1h += c.CacheWrite1h
			out.Output += c.Output
		default:
			out.OtherCalls++
		}
	}
	return out
}

// messageUsage reads the counts of a response without its iterations.
func messageUsage(u Usage) loom.Usage {
	out := loom.Usage{Input: u.InputTokens, CacheRead: u.CacheReadInputTokens, Output: u.OutputTokens}
	out.ServiceTier = u.Speed
	if s := u.ServerToolUse; s != nil {
		out.WebSearches = s.WebSearchRequests
		if s.WebSearchRequests+s.WebFetchRequests == 0 {
			out.OtherCalls = s.CodeExecutionRequests // free beside the others
		}
	}
	if c := u.CacheCreation; c != nil && c.Ephemeral5m+c.Ephemeral1h > 0 {
		out.CacheWrite5m, out.CacheWrite1h = c.Ephemeral5m, c.Ephemeral1h
	} else {
		out.CacheWrite5m = u.CacheCreationInputTokens
	}
	return out
}

func encodeUsage(u loom.Usage) Usage {
	out := Usage{
		InputTokens:              u.Input,
		CacheReadInputTokens:     u.CacheRead,
		CacheCreationInputTokens: u.CacheWrite5m + u.CacheWrite1h,
		OutputTokens:             u.Output,
	}
	if u.CacheWrite5m+u.CacheWrite1h > 0 {
		out.CacheCreation = &CacheCreation{Ephemeral5m: u.CacheWrite5m, Ephemeral1h: u.CacheWrite1h}
	}
	if u.WebSearches > 0 {
		out.ServerToolUse = &ServerToolUse{WebSearchRequests: u.WebSearches}
	}
	return out
}

// EncodeResponse renders resp as a Messages response body. Thinking from
// another dialect gets its signature in an envelope; see [loom.Signature].
func (Messages) EncodeResponse(r *loom.Response, opts *loom.Options) ([]byte, error) {
	for _, p := range r.Parts {
		if p.Kind == loom.PartImage || p.Kind == loom.PartFile {
			if err := opts.Lose("assistant " + p.Kind.String()); err != nil {
				return nil, err
			}
		}
	}
	w := Response{
		ID:      messageID(r.ID),
		Type:    "message",
		Role:    "assistant",
		Model:   opts.ModelOr(r.Model),
		Content: responseBlocks(r.Parts),
		Usage:   encodeUsage(r.Usage),
	}
	stop := encodeStop(r.Stop)
	w.StopReason = &stop
	if r.StopSequence != "" {
		w.StopSequence = &r.StopSequence
	}
	return wire.Marshal(&w)
}

func responseBlocks(parts []loom.Part) []Block {
	blocks := make([]Block, 0, len(parts))
	for _, p := range parts {
		switch p.Kind {
		case loom.PartText:
			blocks = append(blocks, citedBlocks(p)...)
		case loom.PartWebSearch:
			use, result := searchBlocks(p.Search, len(blocks))
			blocks = append(blocks, use, result)
		case loom.PartThinking:
			t, sig := p.Text, p.Signature.Wrap(name)
			blocks = append(blocks, Block{Type: "thinking", Thinking: &t, Signature: &sig})
		case loom.PartRedactedThinking:
			blocks = append(blocks, Block{Type: "redacted_thinking", Data: p.Signature.Wrap(name)})
		case loom.PartToolCall:
			blocks = append(blocks, Block{Type: "tool_use", ID: toolID(p.ToolCall.ID), Name: p.ToolCall.Name, Input: objectArgs(p.ToolCall.Args)})
		}
	}
	return blocks
}

func messageID(id string) string {
	if id == "" {
		return wire.ID("msg_", time.Now().String())
	}
	return id
}

// ResponseUsage reads the usage of a response body, and its error as
// DecodeResponse does.
func (d Messages) ResponseUsage(body []byte) (loom.Usage, error) {
	var w struct {
		Content jsontext.Value `json:"content"`
		Usage   Usage          `json:"usage"`
		Error   jsontext.Value `json:"error"`
	}
	if err := json.Unmarshal(body, &w); err != nil {
		return loom.Usage{}, loom.Malformed(err)
	}
	if jsonx.HasError(w.Error) && jsonx.IsEmpty(w.Content) {
		return decodeUsage(w.Usage), d.DecodeError(0, body)
	}
	return decodeUsage(w.Usage), nil
}

var errorTypes = map[loom.ErrorKind]string{
	loom.ErrorServer:         "api_error",
	loom.ErrorInvalidRequest: "invalid_request_error",
	loom.ErrorAuthentication: "authentication_error",
	loom.ErrorPermission:     "permission_error",
	loom.ErrorNotFound:       "not_found_error",
	loom.ErrorTooLarge:       "request_too_large",
	loom.ErrorRateLimit:      "rate_limit_error",
	loom.ErrorOverloaded:     "overloaded_error",
	loom.ErrorTimeout:        "timeout_error",
}

var errorKinds = map[string]loom.ErrorKind{}

func init() {
	for k, v := range errorTypes {
		errorKinds[v] = k
	}
}

// DecodeError parses an error response.
func (Messages) DecodeError(status int, body []byte) *loom.Error {
	e := &loom.Error{Status: status, Kind: loom.KindOf(status)}
	var w ErrorResponse
	if json.Unmarshal(body, &w) != nil || w.Error.Type == "" {
		e.Message = strings.TrimSpace(string(body))
		if e.Message == "" {
			e.Message = http.StatusText(status)
		}
		return e
	}
	e.Message, e.Type, e.Code = w.Error.Message, w.Error.Type, w.Error.Code
	if k, ok := errorKinds[w.Error.Type]; ok {
		e.Kind = k
	}
	return e
}

// EncodeError renders an error response. Overloaded is status 529.
func (Messages) EncodeError(e *loom.Error) (int, []byte) {
	b, _ := wire.Marshal(ErrorResponse{Type: "error", Error: ErrorBody{Type: errorTypes[e.Kind], Message: e.Message, Code: e.Code}})
	status := loom.StatusOf(e.Kind)
	if e.Kind == loom.ErrorOverloaded {
		status = 529
	}
	return status, b
}
