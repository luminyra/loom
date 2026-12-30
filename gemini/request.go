package gemini

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"maps"
	"strconv"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/loom/internal/wire"
)

// SkipSignature is the thought signature Google documents for function
// calls in history that Gemini did not sign. Gemini 3 rejects a function
// call without a signature, so calls made by other models, or whose
// signature a client dropped, carry this one.
const SkipSignature = "skip_thought_signature_validator"

const (
	serverToolsKey = " server tools"
	genConfigKey   = " generationConfig"
)

// DecodeRequest parses a generateContent request body. The request's Model
// is empty and Stream false, since Gemini carries both in the URL; set them
// from there. Calls without an id get a stable synthetic one, and results
// without an id answer the earliest unanswered call of the same name.
func (API) DecodeRequest(body []byte) (*loom.Request, error) {
	if err := jsonx.CheckDepth(body); err != nil {
		return nil, loom.Malformed(err)
	}
	var w Request
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	r := &loom.Request{}
	extra := w.Extra
	if w.SystemInstruction != nil {
		r.System = decodeParts(w.SystemInstruction.Parts, "system", 0, nil)
	}
	if g := w.GenerationConfig; g != nil {
		r.Temperature, r.TopP, r.TopK = g.Temperature, g.TopP, g.TopK
		r.MaxTokens, r.Stop = g.MaxOutputTokens, g.StopSequences
		schema := g.ResponseJSONSchema
		if len(schema) == 0 {
			schema = jsonSchema(g.ResponseSchema)
		}
		if len(schema) > 0 {
			r.Format = &loom.Format{Kind: loom.FormatJSONSchema, Schema: schema}
		} else if g.ResponseMimeType == "application/json" {
			r.Format = &loom.Format{Kind: loom.FormatJSON}
		}
		if t := g.ThinkingConfig; t != nil {
			r.Reasoning = &loom.Reasoning{}
			if t.ThinkingLevel != "THINKING_LEVEL_UNSPECIFIED" {
				r.Reasoning.Effort = strings.ToLower(t.ThinkingLevel)
			}
			if t.ThinkingBudget != nil {
				switch b := *t.ThinkingBudget; {
				case b == 0:
					r.Reasoning = &loom.Reasoning{Disabled: true}
				case b > 0:
					r.Reasoning.BudgetTokens = b
				}
			}
		}
		if len(g.Extra) > 0 {
			extra = setExtra(extra, genConfigKey, g.Extra)
		}
	}
	var server []Tool
	for _, t := range w.Tools {
		for _, f := range t.FunctionDeclarations {
			params := f.ParametersJSONSchema
			if len(params) == 0 {
				params = jsonSchema(f.Parameters)
			}
			r.Tools = append(r.Tools, loom.Tool{Name: f.Name, Description: f.Description, Parameters: params})
		}
		rest := t.Extra
		for _, k := range []string{"google_search", "googleSearch"} {
			if _, ok := rest[k]; ok {
				if r.WebSearch == nil {
					r.WebSearch = &loom.WebSearch{}
				}
				rest = maps.Clone(rest)
				delete(rest, k)
			}
		}
		if len(rest) > 0 {
			server = append(server, Tool{Extra: rest})
		}
	}
	if len(server) > 0 {
		extra = setExtra(extra, serverToolsKey, server)
	}
	if tc := w.ToolConfig; tc != nil && tc.FunctionCallingConfig != nil {
		c := tc.FunctionCallingConfig
		switch strings.ToUpper(c.Mode) {
		case "ANY", "VALIDATED":
			if len(c.AllowedFunctionNames) == 1 {
				r.ToolChoice = &loom.ToolChoice{Mode: loom.ToolNamed, Name: c.AllowedFunctionNames[0]}
			} else {
				r.ToolChoice = &loom.ToolChoice{Mode: loom.ToolRequired}
			}
		case "NONE":
			r.ToolChoice = &loom.ToolChoice{Mode: loom.ToolNone}
		case "AUTO":
			r.ToolChoice = &loom.ToolChoice{Mode: loom.ToolAuto}
		}
	}
	calls := map[string]*unanswered{} // by function name
	for i, c := range w.Contents {
		role := loom.RoleUser
		if c.Role == "model" {
			role = loom.RoleAssistant
		}
		r.Messages = append(r.Messages, loom.Message{Role: role, Parts: decodeParts(c.Parts, "req", i, calls)})
	}
	if len(extra) > 0 {
		r.Extra = loom.Extra{Dialect: name, Members: extra}
	}
	return r, nil
}

func setExtra(extra map[string]jsontext.Value, key string, v any) map[string]jsontext.Value {
	if extra == nil {
		extra = map[string]jsontext.Value{}
	}
	extra[key], _ = wire.Marshal(v)
	return extra
}

// callID returns a stable ID for the j-th call of content i.
func callID(scope string, i, j int, name string) string {
	return wire.ID("call_", scope, strconv.Itoa(i), strconv.Itoa(j), name)
}

// decodeParts converts the parts of content i, naming calls without an ID
// within scope. calls tracks call IDs by name for results that have no ID.
func decodeParts(parts []Part, scope string, i int, calls map[string]*unanswered) []loom.Part {
	out := make([]loom.Part, 0, len(parts))
	n := 0 // function calls so far
	for _, p := range parts {
		var lp loom.Part
		switch {
		case p.FunctionCall != nil:
			fc := p.FunctionCall
			id := fc.ID
			if id == "" {
				id = callID(scope, i, n, fc.Name)
			}
			n++
			if calls != nil {
				if calls[fc.Name] == nil {
					calls[fc.Name] = &unanswered{open: map[string]int{}}
				}
				calls[fc.Name].add(id)
			}
			lp = loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: id, Name: fc.Name, Args: fc.Args}}
		case p.FunctionResponse != nil:
			fr := p.FunctionResponse
			id := fr.ID
			if q := calls[fr.Name]; q != nil && id == "" {
				id = q.next()
			} else if q != nil {
				q.answer(id)
			}
			lp = loom.Part{Kind: loom.PartToolResult, ToolResult: decodeResult(id, fr)}
		case p.InlineData != nil, p.FileData != nil:
			lp = partMedia(p)
		case p.Text != nil:
			lp = loom.Text(*p.Text)
			if p.Thought {
				lp.Kind = loom.PartThinking
			}
		default:
			if p.ThoughtSignature == "" {
				continue
			}
			lp = loom.Part{Kind: loom.PartThinking}
		}
		if p.ThoughtSignature != "" && p.ThoughtSignature != SkipSignature {
			lp.Signature = loom.ParseSignature(name, p.ThoughtSignature)
		}
		out = append(out, lp)
	}
	return out
}

// unanswered are the calls of one function that have no result yet.
type unanswered struct {
	ids []string // in order, with some that were answered by ID
	// open counts the unanswered calls of an ID.
	open map[string]int
}

func (u *unanswered) add(id string) {
	u.ids = append(u.ids, id)
	u.open[id]++
}

// answer takes the call of an ID, if it is unanswered.
func (u *unanswered) answer(id string) {
	if u.open[id] > 0 {
		u.open[id]--
	}
}

// next takes the earliest unanswered call, or returns "".
func (u *unanswered) next() string {
	for len(u.ids) > 0 {
		id := u.ids[0]
		u.ids = u.ids[1:]
		if u.open[id] > 0 {
			u.open[id]--
			return id
		}
	}
	return ""
}

// partMedia reads the inline data or the file of a part that has one.
func partMedia(p Part) loom.Part {
	if d := p.InlineData; d != nil {
		return media(d.MimeType, &loom.Media{MIMEType: d.MimeType, Data: d.Data})
	}
	return media(p.FileData.MimeType, &loom.Media{MIMEType: p.FileData.MimeType, URL: p.FileData.FileURI})
}

func media(mime string, m *loom.Media) loom.Part {
	if strings.HasPrefix(mime, "image/") {
		return loom.Part{Kind: loom.PartImage, Media: m}
	}
	return loom.Part{Kind: loom.PartFile, Media: m}
}

// decodeResult reads a function response. A response that is one output,
// result, content or error string becomes that text; any other object
// becomes its JSON text.
func decodeResult(id string, fr *FunctionResponse) *loom.ToolResult {
	res := &loom.ToolResult{CallID: id, Name: fr.Name}
	var m map[string]jsontext.Value
	if json.Unmarshal(fr.Response, &m) == nil && len(m) == 1 {
		for k, v := range m {
			var s string
			if (k == "output" || k == "result" || k == "content" || k == "error") && json.Unmarshal(v, &s) == nil {
				res.Content = []loom.Part{loom.Text(s)}
				res.IsError = k == "error"
				return res
			}
		}
	}
	if len(fr.Response) > 0 {
		res.Content = []loom.Part{loom.Text(string(fr.Response))}
	}
	return res
}

// EncodeRequest renders req as a generateContent request body; req.Model
// and req.Stream belong in the URL. Thinking goes back only with a Gemini
// signature, function calls carry [SkipSignature] when they have none, and
// tools are declared with parametersJsonSchema.
func (API) EncodeRequest(r *loom.Request, opts *loom.Options) ([]byte, error) {
	w := Request{Contents: []Content{}}
	g := &GenerationConfig{Temperature: r.Temperature, TopP: r.TopP, TopK: r.TopK, MaxOutputTokens: r.MaxTokens, StopSequences: r.Stop}
	if f := r.Format; f != nil {
		g.ResponseMimeType = "application/json"
		if f.Kind == loom.FormatJSONSchema {
			g.ResponseJSONSchema = f.Schema
		}
	}
	if rs := r.Reasoning; rs != nil {
		if rs.Disabled {
			g.ThinkingConfig = &ThinkingConfig{ThinkingBudget: new(0)}
		} else {
			g.ThinkingConfig = &ThinkingConfig{ThinkingBudget: new(rs.Budget()), IncludeThoughts: true}
		}
	}
	if len(r.System) > 0 {
		parts, err := encodeParts(r.System, nil, false, opts)
		if err != nil {
			return nil, err
		}
		w.SystemInstruction = &Content{Parts: parts}
	}
	names := map[string]string{}
	for _, m := range r.Messages {
		for _, p := range m.Parts {
			if p.Kind == loom.PartToolCall {
				names[p.ToolCall.ID] = p.ToolCall.Name
			}
		}
	}
	for _, m := range r.Messages {
		model := m.Role == loom.RoleAssistant
		parts, err := encodeParts(m.Parts, names, model, opts)
		if err != nil {
			return nil, err
		}
		if len(parts) == 0 {
			continue
		}
		role := "user"
		if model {
			role = "model"
		}
		if n := len(w.Contents); n > 0 && w.Contents[n-1].Role == role {
			w.Contents[n-1].Parts = append(w.Contents[n-1].Parts, parts...)
			continue
		}
		w.Contents = append(w.Contents, Content{Role: role, Parts: parts})
	}
	if len(r.Tools) > 0 {
		decls := make([]FunctionDeclaration, 0, len(r.Tools))
		for _, t := range r.Tools {
			decls = append(decls, FunctionDeclaration{Name: t.Name, Description: t.Description, ParametersJSONSchema: t.Parameters})
		}
		w.Tools = []Tool{{FunctionDeclarations: decls}}
	}
	if ws := r.WebSearch; ws != nil {
		if ws.Required || ws.MaxUses > 0 || ws.Location != nil || ws.ContextSize != "" || len(ws.AllowedDomains)+len(ws.BlockedDomains) > 0 {
			if err := opts.Lose("web search options"); err != nil {
				return nil, err
			}
		}
		w.Tools = append(w.Tools, Tool{Extra: map[string]jsontext.Value{"google_search": jsontext.Value("{}")}})
	}
	if tc := r.ToolChoice; tc != nil {
		c := &FunctionCallingConfig{Mode: "AUTO"}
		switch tc.Mode {
		case loom.ToolNone:
			c.Mode = "NONE"
		case loom.ToolRequired:
			c.Mode = "ANY"
		case loom.ToolNamed:
			c.Mode, c.AllowedFunctionNames = "ANY", []string{tc.Name}
		}
		w.ToolConfig = &ToolConfig{FunctionCallingConfig: c}
	}
	if err := opts.LoseExtra(name, r.Extra); err != nil {
		return nil, err
	}
	for k, v := range r.Extra.For(name) {
		switch k {
		case serverToolsKey:
			var server []Tool
			if json.Unmarshal(v, &server) == nil {
				w.Tools = append(w.Tools, server...)
			}
		case genConfigKey:
			_ = json.Unmarshal(v, &g.Extra)
		default:
			if jsonx.IsLost(k) {
				continue
			}
			if w.Extra == nil {
				w.Extra = map[string]jsontext.Value{}
			}
			w.Extra[k] = v
		}
	}
	if g.Temperature != nil || g.TopP != nil || g.TopK != nil || g.MaxOutputTokens > 0 || len(g.StopSequences) > 0 ||
		g.ResponseMimeType != "" || g.ThinkingConfig != nil || len(g.Extra) > 0 {
		w.GenerationConfig = g
	}
	return wire.Marshal(&w)
}

func encodeParts(parts []loom.Part, names map[string]string, model bool, opts *loom.Options) ([]Part, error) {
	out := make([]Part, 0, len(parts))
	for _, p := range parts {
		sig, _ := p.Signature.For(name)
		var gp Part
		switch p.Kind {
		case loom.PartText:
			t := p.Text
			gp = Part{Text: &t, ThoughtSignature: sig}
		case loom.PartThinking:
			if sig == "" {
				continue
			}
			t := p.Text
			gp = Part{Text: &t, Thought: true, ThoughtSignature: sig}
		case loom.PartImage, loom.PartFile:
			mp, ok := mediaPart(p.Media)
			if !ok {
				continue
			}
			gp = mp
		case loom.PartToolCall:
			if sig == "" {
				sig = SkipSignature
			}
			gp = Part{FunctionCall: &FunctionCall{Name: p.ToolCall.Name, Args: wire.Args(p.ToolCall.Args)}, ThoughtSignature: sig}
		case loom.PartToolResult:
			res := p.ToolResult
			n := res.Name
			if n == "" {
				n = names[res.CallID]
			}
			resp, err := encodeResult(res, opts)
			if err != nil {
				return nil, err
			}
			gp = Part{FunctionResponse: &FunctionResponse{Name: n, Response: resp}}
		default:
			continue
		}
		out = append(out, gp)
	}
	return out, nil
}

// encodeResult renders a result as the object a function response holds: a
// JSON object result as it is, other text under output, or error.
func encodeResult(res *loom.ToolResult, opts *loom.Options) (jsontext.Value, error) {
	var text strings.Builder
	for _, c := range res.Content {
		if c.Kind == loom.PartText {
			text.WriteString(c.Text)
		} else if err := opts.Lose("tool result " + c.Kind.String()); err != nil {
			return nil, err
		}
	}
	s := text.String()
	if v := jsontext.Value(s); !res.IsError && v.Kind() == '{' && v.IsValid() {
		return v, nil
	}
	key := "output"
	if res.IsError {
		key = "error"
	}
	return wire.Marshal(map[string]string{key: s})
}

// PrepareRequest returns body unchanged.
func (API) PrepareRequest(body []byte) ([]byte, error) { return body, nil }
