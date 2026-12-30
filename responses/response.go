package responses

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"errors"
	"strconv"
	"strings"
	"time"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/loom/internal/wire"
	"github.com/luminyra/loom/openai"
)

// DecodeResponse parses a Responses response body. One with status failed,
// or that reports an error instead of an answer, fails with that
// *loom.Error, beside a response with the usage it reports.
func (API) DecodeResponse(body []byte) (*loom.Response, error) {
	u, err := usageOf(body)
	if err != nil {
		if _, ok := errors.AsType[*loom.Error](err); !ok {
			return nil, err
		}
		r := &loom.Response{Usage: u}
		var w struct {
			ID     string `json:"id"`
			Model  string `json:"model"`
			Status string `json:"status"`
		}
		if json.Unmarshal(body, &w) == nil {
			r.ID, r.Model, r.RawStop = w.ID, w.Model, w.Status
		}
		return r, err
	}
	var w Response
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	return decodeResponse(&w), nil
}

func decodeResponse(w *Response) *loom.Response {
	r := &loom.Response{ID: w.ID, Model: w.Model, Created: w.CreatedAt, Usage: decodeUsage(w.Usage, w.ServiceTier)}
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
		case "custom_tool_call":
			if it.Input != nil {
				r.Unseen += len(*it.Input)
			}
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
	for _, it := range w.Output {
		countCall(&r.Usage, it.Type)
	}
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

// decodeUsage reads the usage of an answer that names its service tier.
func decodeUsage(u *Usage, tier string) loom.Usage {
	if u == nil {
		return loom.Usage{}
	}
	d := u.InputTokensDetails
	var long int64
	if w := d.CacheWriteDetails; w != nil {
		long = min(max(0, w.TTL12h), d.CacheWriteTokens)
	}
	return loom.Usage{
		Input:        max(0, u.InputTokens-d.CachedTokens-d.CacheWriteTokens),
		CacheRead:    d.CachedTokens,
		CacheWrite5m: d.CacheWriteTokens - long,
		CacheWrite1h: long,
		Output:       u.OutputTokens,
		Reasoning:    u.OutputTokensDetails.ReasoningTokens,
		ServiceTier:  tier,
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
		case loom.PartImage, loom.PartFile:
			if !isImage(p.Kind, p.Media) {
				if err := opts.Lose("assistant " + p.Kind.String()); err != nil {
					return nil, err
				}
				continue
			}
			flush()
			w.Output = append(w.Output, imageItem(itemID("ig_", w.ID, len(w.Output)), "completed", p.Media))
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

// isImage reports media that an image_generation_call item can hold: an
// inline image.
func isImage(kind loom.PartKind, m *loom.Media) bool {
	return kind == loom.PartImage && m != nil && m.Data != ""
}

// imageItem renders a generated image as an image_generation_call item,
// with the image once it is completed.
func imageItem(id, status string, m *loom.Media) Item {
	it := Item{Type: "image_generation_call", ID: id, Status: status}
	if status == "completed" {
		it.Result = &m.Data
		it.OutputFormat = strings.TrimPrefix(m.MIMEType, "image/")
	}
	return it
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

// ResponseUsage reads the usage of a response body, and its error as
// DecodeResponse does.
func (API) ResponseUsage(body []byte) (loom.Usage, error) { return usageOf(body) }

func usageOf(body []byte) (loom.Usage, error) {
	var w struct {
		Status string         `json:"status"`
		Error  jsontext.Value `json:"error"`
		Usage  *Usage         `json:"usage"`
		Output []struct {
			Type string `json:"type"`
		} `json:"output"`
		Tier jsontext.Value `json:"service_tier"`
	}
	if err := json.Unmarshal(body, &w); err != nil {
		return loom.Usage{}, loom.Malformed(err)
	}
	var tier string
	_ = json.Unmarshal(w.Tier, &tier)
	u := decodeUsage(w.Usage, tier)
	for _, it := range w.Output {
		countCall(&u, it.Type)
	}
	hasError := jsonx.HasError(w.Error)
	switch {
	case w.Status == "failed" && !hasError:
		return u, &loom.Error{Message: "response failed"}
	case w.Status == "failed", w.Status == "" && len(w.Output) == 0 && hasError:
		return u, decodeError(body)
	}
	return u, nil
}

// decodeError reads the error member of a failed response, or of an error
// event of a stream.
func decodeError(body []byte) *loom.Error {
	e := openai.DecodeError(0, body)
	if k := errorKind(e.Type); k != loom.ErrorServer {
		e.Kind = k
	}
	return e
}

// DecodeError parses an error response, which has the Chat Completions
// form.
func (API) DecodeError(status int, body []byte) *loom.Error { return openai.DecodeError(status, body) }

// EncodeError renders an error response.
func (API) EncodeError(e *loom.Error) (int, []byte) { return openai.EncodeError(e) }
