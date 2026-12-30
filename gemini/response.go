package gemini

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"net/http"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/loom/internal/wire"
)

// DecodeResponse parses a generateContent response body. Only the first
// candidate is kept. A body that reports an error instead fails with that
// *loom.Error, beside a response with the usage it reports.
func (API) DecodeResponse(body []byte) (*loom.Response, error) {
	var w Response
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	r := &loom.Response{ID: w.ResponseID, Model: w.ModelVersion, Usage: decodeUsage(w.UsageMetadata)}
	if len(w.Candidates) == 0 {
		if w.Error != nil && (w.Error.Message != "" || w.Error.Status != "") {
			return r, decodeErrorBody(w.Error.Code, w.Error)
		}
		r.Stop = loom.StopEnd
		if w.PromptFeedback != nil && w.PromptFeedback.BlockReason != "" {
			r.Stop, r.RawStop = loom.StopContentFilter, w.PromptFeedback.BlockReason
		}
		return r, nil
	}
	countGrounding(&r.Usage, w.Candidates)
	r.Unseen = unseen(w.Candidates)
	c := w.Candidates[0]
	r.Parts = decodeParts(c.Content.Parts, w.ResponseID, 0, nil)
	r.Stop, r.RawStop = decodeFinish(c.FinishReason, r.Parts), c.FinishReason
	return r, nil
}

func decodeFinish(reason string, parts []loom.Part) loom.StopReason {
	switch reason {
	case "MAX_TOKENS":
		return loom.StopMaxTokens
	case "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY":
		return loom.StopContentFilter
	}
	for _, p := range parts {
		if p.Kind == loom.PartToolCall {
			return loom.StopToolUse
		}
	}
	return loom.StopEnd
}

func encodeFinish(s loom.StopReason) string {
	switch s {
	case loom.StopMaxTokens:
		return "MAX_TOKENS"
	case loom.StopContentFilter, loom.StopRefusal:
		return "SAFETY"
	}
	return "STOP"
}

func decodeUsage(u *UsageMetadata) loom.Usage {
	if u == nil {
		return loom.Usage{}
	}
	return loom.Usage{
		Input:     max(0, u.PromptTokenCount+u.ToolUsePromptTokenCount-u.CachedContentTokenCount),
		CacheRead: u.CachedContentTokenCount,
		Output:    u.CandidatesTokenCount + u.ThoughtsTokenCount,
		Reasoning: u.ThoughtsTokenCount,

		ServiceTier: u.ServiceTier,
	}
}

// countGrounding counts the queries of grounding with Google Search, or one
// for sources without a query, and grounding with Google Maps.
func countGrounding(u *loom.Usage, candidates []Candidate) {
	for _, c := range candidates {
		if c.Grounding == nil {
			continue
		}
		web, maps := int64(len(c.Grounding.WebSearchQueries)), int64(0)
		for _, s := range c.Grounding.GroundingChunks {
			if len(s.Web) > 0 {
				web = max(web, 1)
			}
			if len(s.Maps) > 0 {
				maps = 1
			}
		}
		u.WebSearches += web
		u.OtherCalls += maps
	}
}

// unseen counts the output of the candidates after the first, which are left
// out.
func unseen(candidates []Candidate) int {
	n := 0
	for i, c := range candidates {
		if i == 0 {
			continue
		}
		for _, p := range c.Content.Parts {
			if p.Text != nil {
				n += len(*p.Text)
			}
			if p.FunctionCall != nil {
				n += len(p.FunctionCall.Args)
			}
		}
	}
	return n
}

func encodeUsage(u loom.Usage) *UsageMetadata {
	return &UsageMetadata{
		PromptTokenCount:        u.TotalInput(),
		CachedContentTokenCount: u.CacheRead,
		CandidatesTokenCount:    u.Output - u.Reasoning,
		ThoughtsTokenCount:      u.Reasoning,
		TotalTokenCount:         u.Total(),
	}
}

// EncodeResponse renders resp as a generateContent response body.
func (API) EncodeResponse(r *loom.Response, opts *loom.Options) ([]byte, error) {
	parts, err := responseParts(r.Parts, opts)
	if err != nil {
		return nil, err
	}
	w := Response{
		Candidates:    []Candidate{{Content: Content{Role: "model", Parts: parts}, FinishReason: encodeFinish(r.Stop)}},
		UsageMetadata: encodeUsage(r.Usage),
		ModelVersion:  opts.ModelOr(r.Model),
		ResponseID:    r.ID,
	}
	return wire.Marshal(&w)
}

func responseParts(parts []loom.Part, opts *loom.Options) ([]Part, error) {
	out := make([]Part, 0, len(parts))
	for _, p := range parts {
		if p.Kind == loom.PartToolCall && truncated(p.ToolCall.Args) {
			if err := opts.Lose(truncatedCall); err != nil {
				return nil, err
			}
			continue
		}
		if gp, ok := responsePart(p); ok {
			out = append(out, gp)
		}
	}
	return out, nil
}

// truncatedCall names the loss of a call whose arguments the token limit
// cut. Gemini sends calls whole: one with other arguments, or none, would
// run as something the model did not ask for.
const truncatedCall = "truncated tool call"

// truncated reports arguments that are not a JSON object, as those of a
// truncated call are not.
func truncated(args jsontext.Value) bool {
	return len(args) > 0 && (args.Kind() != '{' || !args.IsValid())
}

func responsePart(p loom.Part) (Part, bool) {
	sig := p.Signature.Wrap(name)
	switch p.Kind {
	case loom.PartText:
		t := p.Text
		return Part{Text: &t, ThoughtSignature: sig}, true
	case loom.PartThinking, loom.PartRedactedThinking:
		t := p.Text
		return Part{Text: &t, Thought: true, ThoughtSignature: sig}, true
	case loom.PartToolCall:
		return Part{FunctionCall: &FunctionCall{ID: p.ToolCall.ID, Name: p.ToolCall.Name, Args: wire.Args(p.ToolCall.Args)}, ThoughtSignature: sig}, true
	case loom.PartImage, loom.PartFile:
		if gp, ok := mediaPart(p.Media); ok {
			gp.ThoughtSignature = sig
			return gp, true
		}
	}
	return Part{}, false
}

// mediaPart renders an image or a file, unless it has no content.
func mediaPart(m *loom.Media) (Part, bool) {
	switch {
	case m == nil:
	case m.Data != "":
		return Part{InlineData: &Blob{MimeType: m.MIMEType, Data: m.Data}}, true
	case m.URL != "":
		return Part{FileData: &FileData{MimeType: m.MIMEType, FileURI: m.URL}}, true
	case m.FileID != "":
		return Part{FileData: &FileData{MimeType: m.MIMEType, FileURI: m.FileID}}, true
	}
	return Part{}, false
}

// ResponseUsage reads the usage of a response body, and its error as
// DecodeResponse does.
func (API) ResponseUsage(body []byte) (loom.Usage, error) {
	var w struct {
		UsageMetadata *UsageMetadata `json:"usageMetadata,case:ignore"`
		Candidates    jsontext.Value `json:"candidates"`
		Error         *ErrorBody     `json:"error"`
	}
	if err := json.Unmarshal(body, &w); err != nil {
		return loom.Usage{}, loom.Malformed(err)
	}
	u := decodeUsage(w.UsageMetadata)
	if e := w.Error; e != nil && (e.Message != "" || e.Status != "") && jsonx.IsEmpty(w.Candidates) {
		return u, decodeErrorBody(e.Code, e)
	}
	var grounded []Candidate
	if json.Unmarshal(w.Candidates, &grounded) == nil {
		countGrounding(&u, grounded)
	}
	return u, nil
}

var statuses = map[loom.ErrorKind]string{
	loom.ErrorServer:         "INTERNAL",
	loom.ErrorInvalidRequest: "INVALID_ARGUMENT",
	loom.ErrorAuthentication: "UNAUTHENTICATED",
	loom.ErrorPermission:     "PERMISSION_DENIED",
	loom.ErrorNotFound:       "NOT_FOUND",
	loom.ErrorTooLarge:       "INVALID_ARGUMENT",
	loom.ErrorRateLimit:      "RESOURCE_EXHAUSTED",
	loom.ErrorOverloaded:     "UNAVAILABLE",
	loom.ErrorTimeout:        "DEADLINE_EXCEEDED",
}

var kinds = map[string]loom.ErrorKind{
	"INVALID_ARGUMENT":    loom.ErrorInvalidRequest,
	"FAILED_PRECONDITION": loom.ErrorInvalidRequest,
	"UNAUTHENTICATED":     loom.ErrorAuthentication,
	"PERMISSION_DENIED":   loom.ErrorPermission,
	"NOT_FOUND":           loom.ErrorNotFound,
	"RESOURCE_EXHAUSTED":  loom.ErrorRateLimit,
	"UNAVAILABLE":         loom.ErrorOverloaded,
	"DEADLINE_EXCEEDED":   loom.ErrorTimeout,
	"INTERNAL":            loom.ErrorServer,
}

func decodeErrorBody(status int, b *ErrorBody) *loom.Error {
	e := &loom.Error{Status: status, Kind: loom.KindOf(status), Message: b.Message, Type: b.Status}
	if k, ok := kinds[b.Status]; ok {
		e.Kind = k
	}
	for _, d := range b.Details {
		if d.Type == errorInfo && d.Reason != "" {
			e.Code = d.Reason
			break
		}
	}
	return e
}

// DecodeError parses an error response. Some Google endpoints wrap it in an
// array.
func (API) DecodeError(status int, body []byte) *loom.Error {
	var w ErrorResponse
	trimmed := strings.TrimSpace(string(body))
	if strings.HasPrefix(trimmed, "[") {
		var ws []ErrorResponse
		if json.Unmarshal(body, &ws) == nil && len(ws) > 0 {
			w = ws[0]
		}
	} else {
		_ = json.Unmarshal(body, &w)
	}
	if w.Error.Message == "" && w.Error.Status == "" {
		msg := trimmed
		if msg == "" {
			msg = http.StatusText(status)
		}
		return &loom.Error{Status: status, Kind: loom.KindOf(status), Message: msg}
	}
	return decodeErrorBody(status, &w.Error)
}

// EncodeError renders an error response.
func (API) EncodeError(e *loom.Error) (int, []byte) {
	status := loom.StatusOf(e.Kind)
	body := ErrorBody{Code: status, Message: e.Message, Status: statuses[e.Kind]}
	if e.Code != "" {
		body.Details = []ErrorDetail{{Type: errorInfo, Reason: e.Code}}
	}
	b, _ := wire.Marshal(ErrorResponse{Error: body})
	return status, b
}
