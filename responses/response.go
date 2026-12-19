package responses

import (
	"encoding/json/v2"
	"strconv"
	"time"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/wire"
	"github.com/luminyra/loom/openai"
)

// DecodeResponse parses a Responses response body.
func (API) DecodeResponse(body []byte) (*loom.Response, error) {
	var w Response
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	return decodeResponse(&w), nil
}

func decodeResponse(w *Response) *loom.Response {
	r := &loom.Response{ID: w.ID, Model: w.Model, Created: w.CreatedAt, Usage: decodeUsage(w.Usage)}
	refusal := false
	for _, it := range w.Output {
		switch it.Type {
		case "message":
			for _, p := range it.Content.Parts {
				switch p.Type {
				case "output_text":
					part := loom.Text(p.text())
					part.Citations = decodeCitations(p.Annotations)
					r.Parts = append(r.Parts, part)
				case "refusal":
					refusal = true
					r.Parts = append(r.Parts, loom.Text(p.Refusal))
				}
			}
		case "reasoning":
			r.Parts = append(r.Parts, decodeReasoning(it))
		case "web_search_call":
			r.Parts = append(r.Parts, loom.Part{Kind: loom.PartWebSearch, Search: decodeSearch(it)})
		case "function_call":
			args := ""
			if it.Arguments != nil {
				args = *it.Arguments
			}
			r.Parts = append(r.Parts, loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: it.CallID, Name: it.Name, Args: wire.ParseArgs(args)}})
		}
	}
	r.Usage.WebSearches = countSearches(w.Output)
	r.Stop = decodeStop(w.Status, w.IncompleteDetails, r.Parts, refusal)
	r.RawStop = w.Status
	if d := w.IncompleteDetails; w.Status == "incomplete" && d != nil && d.Reason != "" {
		r.RawStop = d.Reason
	}
	return r
}

func decodeStop(status string, d *IncompleteDetails, parts []loom.Part, refusal bool) loom.StopReason {
	if status == "incomplete" && d != nil {
		switch d.Reason {
		case "max_output_tokens":
			return loom.StopMaxTokens
		case "content_filter":
			return loom.StopContentFilter
		}
	}
	for _, p := range parts {
		if p.Kind == loom.PartToolCall {
			return loom.StopToolUse
		}
	}
	if refusal {
		return loom.StopRefusal
	}
	return loom.StopEnd
}

func decodeUsage(u *Usage) loom.Usage {
	if u == nil {
		return loom.Usage{}
	}
	return loom.Usage{
		Input:     max(0, u.InputTokens-u.InputTokensDetails.CachedTokens),
		CacheRead: u.InputTokensDetails.CachedTokens,
		Output:    u.OutputTokens,
		Reasoning: u.OutputTokensDetails.ReasoningTokens,
	}
}

func encodeUsage(u loom.Usage) *Usage {
	return &Usage{
		InputTokens:         u.TotalInput(),
		InputTokensDetails:  InputDetails{CachedTokens: u.CacheRead},
		OutputTokens:        u.Output,
		OutputTokensDetails: OutputDetails{ReasoningTokens: u.Reasoning},
		TotalTokens:         u.Total(),
	}
}

// statusOf returns the status and incomplete details of a stop reason.
func statusOf(s loom.StopReason) (string, *IncompleteDetails) {
	switch s {
	case loom.StopMaxTokens:
		return "incomplete", &IncompleteDetails{Reason: "max_output_tokens"}
	case loom.StopContentFilter:
		return "incomplete", &IncompleteDetails{Reason: "content_filter"}
	}
	return "completed", nil
}

// EncodeResponse renders resp as a Responses response body. Thinking from
// another dialect is a reasoning item whose encrypted_content holds the
// signature in an envelope; see [loom.Signature].
func (API) EncodeResponse(r *loom.Response, opts *loom.Options) ([]byte, error) {
	w := Response{
		ID:        responseID(r.ID),
		Object:    "response",
		CreatedAt: createdAt(r.Created),
		Model:     opts.ModelOr(r.Model),
		Usage:     encodeUsage(r.Usage),
	}
	w.Status, w.IncompleteDetails = statusOf(r.Stop)
	w.Output = []Item{}
	var text []Part
	flush := func() {
		if len(text) > 0 {
			w.Output = append(w.Output, messageItem(itemID("msg_", w.ID, len(w.Output)), "completed", text))
			text = nil
		}
	}
	for _, p := range r.Parts {
		switch p.Kind {
		case loom.PartText:
			t := p.Text
			if r.Stop == loom.StopRefusal {
				text = append(text, Part{Type: "refusal", Refusal: t})
			} else {
				text = append(text, Part{Type: "output_text", Text: &t, Annotations: encodeCitations(p.Citations)})
			}
		case loom.PartWebSearch:
			flush()
			w.Output = append(w.Output, searchItem(itemID("ws_", w.ID, len(w.Output)), "completed", p.Search))
		case loom.PartThinking, loom.PartRedactedThinking:
			flush()
			w.Output = append(w.Output, reasoningItem(itemID("rs_", w.ID, len(w.Output)), p.Text, p.Signature))
		case loom.PartToolCall:
			flush()
			w.Output = append(w.Output, callItem(itemID("fc_", w.ID, len(w.Output)), "completed", p.ToolCall.ID, p.ToolCall.Name, wire.ArgsString(p.ToolCall.Args)))
		}
	}
	flush()
	return wire.Marshal(&w)
}

func messageItem(id, status string, parts []Part) Item {
	if parts == nil {
		parts = []Part{}
	}
	return Item{Type: "message", ID: id, Status: status, Role: "assistant", Content: Content{Parts: parts}}
}

func callItem(id, status, callID, name, args string) Item {
	return Item{Type: "function_call", ID: id, Status: status, CallID: callID, Name: name, Arguments: &args}
}

// reasoningItem renders thinking as a reasoning item. A signature of this
// dialect brings its own item ID.
func reasoningItem(id, text string, sig loom.Signature) Item {
	it := Item{Type: "reasoning", ID: id, Summary: []Part{}}
	if text != "" {
		it.Summary = []Part{{Type: "summary_text", Text: &text}}
	}
	if v, ok := sig.For(name); ok {
		sid, enc := splitSig(v)
		if sid != "" {
			it.ID = sid
		}
		it.EncryptedContent = enc
	} else {
		it.EncryptedContent = sig.Wrap(name)
	}
	return it
}

func itemID(prefix, responseID string, n int) string {
	return wire.ID(prefix, responseID, strconv.Itoa(n))
}

func responseID(id string) string {
	if id == "" {
		return wire.ID("resp_", time.Now().String())
	}
	return id
}

func createdAt(t int64) int64 {
	if t == 0 {
		return time.Now().Unix()
	}
	return t
}

// ResponseUsage reads the usage of a response body.
func (API) ResponseUsage(body []byte) (loom.Usage, error) {
	var w struct {
		Usage  *Usage `json:"usage"`
		Output []struct {
			Type string `json:"type"`
		} `json:"output"`
	}
	if err := json.Unmarshal(body, &w); err != nil {
		return loom.Usage{}, loom.Malformed(err)
	}
	u := decodeUsage(w.Usage)
	for _, it := range w.Output {
		if it.Type == "web_search_call" {
			u.WebSearches++
		}
	}
	return u, nil
}

// DecodeError parses an error response, which has the Chat Completions
// form.
func (API) DecodeError(status int, body []byte) *loom.Error { return openai.DecodeError(status, body) }

// EncodeError renders an error response.
func (API) EncodeError(e *loom.Error) (int, []byte) { return openai.EncodeError(e) }
