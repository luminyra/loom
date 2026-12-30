package responses

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"maps"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/loom/internal/wire"
)

// serverToolsKey keeps built-in tools in Extra under a name that no request
// member has.
const serverToolsKey = " server tools"

// DecodeRequest parses a Responses request body. A request that continues a
// stored response or conversation fails with [loom.ErrStateful].
func (API) DecodeRequest(body []byte) (*loom.Request, error) {
	if err := jsonx.CheckDepth(body); err != nil {
		return nil, loom.Malformed(err)
	}
	var w Request
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	if w.PreviousResponseID != "" || (len(w.Conversation) > 0 && w.Conversation.Kind() != 'n') {
		return nil, loom.ErrStateful
	}
	r := &loom.Request{
		Model:             w.Model,
		MaxTokens:         w.MaxOutputTokens,
		Temperature:       w.Temperature,
		TopP:              w.TopP,
		Stream:            w.Stream,
		User:              w.User,
		ParallelToolCalls: w.ParallelToolCalls,
	}
	if w.Instructions != "" {
		r.System = []loom.Part{loom.Text(w.Instructions)}
	}
	if rs := w.Reasoning; rs != nil && rs.Effort != "" {
		if rs.Effort == "none" {
			r.Reasoning = &loom.Reasoning{Disabled: true}
		} else {
			r.Reasoning = &loom.Reasoning{Effort: rs.Effort}
		}
	}
	if t := w.Text; t != nil && t.Format != nil {
		switch f := t.Format; f.Type {
		case "json_object":
			r.Format = &loom.Format{Kind: loom.FormatJSON}
		case "json_schema":
			r.Format = &loom.Format{Kind: loom.FormatJSONSchema, Name: f.Name, Schema: f.Schema, Strict: f.Strict}
		}
	}
	var server []Tool
	for _, t := range w.Tools {
		if isSearchTool(t.Type) {
			if r.WebSearch == nil {
				r.WebSearch = decodeSearchTool(t)
			}
			continue
		}
		if t.Type != "function" {
			server = append(server, t)
			continue
		}
		r.Tools = append(r.Tools, loom.Tool{Name: t.Name, Description: t.Description, Parameters: t.Parameters, Strict: t.Strict})
	}
	tc, err := decodeToolChoice(w.ToolChoice)
	if err != nil {
		return nil, err
	}
	r.ToolChoice = tc
	extra := w.Extra
	if ws := r.WebSearch; ws != nil {
		only := len(r.Tools) == 0 && len(server) == 0
		if searchChoice(w.ToolChoice) || (only && tc != nil && tc.Mode == loom.ToolRequired) {
			ws.Required, r.ToolChoice = true, nil
		}
		if v, ok := extra["max_tool_calls"]; ok {
			var n int
			if json.Unmarshal(v, &n) == nil && n > 0 {
				ws.MaxUses = n
				extra = maps.Clone(extra)
				delete(extra, "max_tool_calls")
			}
		}
	}
	if w.Input.Items == nil && w.Input.Text != "" {
		r.Messages = []loom.Message{{Role: loom.RoleUser, Parts: []loom.Part{loom.Text(w.Input.Text)}}}
	}
	var lost jsonx.Lost
	for _, it := range w.Input.Items {
		if err := decodeItem(r, it, &lost); err != nil {
			return nil, err
		}
	}
	extra = lost.Into(extra)
	if len(server) > 0 {
		if extra == nil {
			extra = map[string]jsontext.Value{}
		}
		extra[serverToolsKey], _ = wire.Marshal(server)
	}
	if len(extra) > 0 {
		r.Extra = loom.Extra{Dialect: name, Members: extra}
	}
	return r, nil
}

func decodeToolChoice(v jsontext.Value) (*loom.ToolChoice, error) {
	switch v.Kind() {
	case 0, 'n':
		return nil, nil
	case '"':
		var s string
		if err := json.Unmarshal(v, &s); err != nil {
			return nil, loom.Malformed(err)
		}
		switch s {
		case "none":
			return &loom.ToolChoice{Mode: loom.ToolNone}, nil
		case "required":
			return &loom.ToolChoice{Mode: loom.ToolRequired}, nil
		}
		return &loom.ToolChoice{Mode: loom.ToolAuto}, nil
	}
	var o struct {
		Type string `json:"type"`
		Name string `json:"name"`
	}
	if err := json.Unmarshal(v, &o); err != nil {
		return nil, loom.Malformed(err)
	}
	if o.Type != "function" {
		return nil, nil
	}
	return &loom.ToolChoice{Mode: loom.ToolNamed, Name: o.Name}, nil
}

func appendPart(r *loom.Request, role loom.Role, p loom.Part, merge func([]loom.Part) bool) {
	if n := len(r.Messages); n > 0 && r.Messages[n-1].Role == role && merge(r.Messages[n-1].Parts) {
		r.Messages[n-1].Parts = append(r.Messages[n-1].Parts, p)
		return
	}
	r.Messages = append(r.Messages, loom.Message{Role: role, Parts: []loom.Part{p}})
}

func always([]loom.Part) bool { return true }

// onlyResults reports the parts of a message made of the results of tools,
// which hold nothing else: the first tells.
func onlyResults(parts []loom.Part) bool {
	return len(parts) == 0 || parts[0].Kind == loom.PartToolResult
}

func decodeItem(r *loom.Request, it Item, lost *jsonx.Lost) error {
	switch it.Type {
	case "", "message":
		parts := decodeContent(it.Content, lost)
		switch it.Role {
		case "system", "developer":
			r.System = append(r.System, parts...)
		case "assistant":
			for _, p := range parts {
				appendPart(r, loom.RoleAssistant, p, always)
			}
		default:
			r.Messages = append(r.Messages, loom.Message{Role: loom.RoleUser, Parts: parts})
		}
	case "function_call":
		args := ""
		if it.Arguments != nil {
			args = *it.Arguments
		}
		appendPart(r, loom.RoleAssistant, loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: it.CallID, Name: it.Name, Args: wire.ParseArgs(args)}}, always)
	case "custom_tool_call":
		// A custom tool takes text; a function takes an object, so the text
		// becomes its one argument.
		var in struct {
			Input string `json:"input"`
		}
		if it.Input != nil {
			in.Input = *it.Input
		}
		args, _ := wire.Marshal(in)
		appendPart(r, loom.RoleAssistant, loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: it.CallID, Name: it.Name, Args: args}}, always)
	case "function_call_output", "custom_tool_call_output":
		res := &loom.ToolResult{CallID: it.CallID}
		switch it.Output.Kind() {
		case '"':
			var s string
			if err := json.Unmarshal(it.Output, &s); err != nil {
				return loom.Malformed(err)
			}
			res.Content = []loom.Part{loom.Text(s)}
		case '[':
			var parts []Part
			if err := json.Unmarshal(it.Output, &parts); err != nil {
				return loom.Malformed(err)
			}
			res.Content = decodeContent(Content{Parts: parts}, lost)
		}
		appendPart(r, loom.RoleUser, loom.Part{Kind: loom.PartToolResult, ToolResult: res}, onlyResults)
	case "reasoning":
		appendPart(r, loom.RoleAssistant, decodeReasoning(it), always)
	case "item_reference":
		return loom.ErrStateful
	default:
		lost.Add(it.Type)
	}
	return nil
}

func decodeReasoning(it Item) loom.Part {
	var text strings.Builder
	for i, s := range it.Summary {
		if i > 0 {
			text.WriteString("\n\n")
		}
		text.WriteString(s.text())
	}
	if text.Len() == 0 {
		for _, c := range it.Content.Parts {
			text.WriteString(c.text())
		}
	}
	p := loom.Part{Kind: loom.PartThinking, Text: text.String()}
	if it.EncryptedContent != "" {
		p.Signature = loom.ParseSignature(name, it.EncryptedContent)
		if p.Signature.Origin == name {
			p.Signature.Value = joinSig(it.ID, it.EncryptedContent)
		}
	}
	return p
}

// joinSig keeps a reasoning item's ID with its encrypted content, since
// OpenAI wants both back.
func joinSig(id, enc string) string { return id + "|" + enc }

func splitSig(v string) (id, enc string) {
	if before, after, ok := strings.Cut(v, "|"); ok {
		return before, after
	}
	return "", v
}

// decodeContent reads content, adding to lost the kinds of parts that have no
// neutral form.
func decodeContent(c Content, lost *jsonx.Lost) []loom.Part {
	if c.Parts == nil {
		if c.Text == "" {
			return nil
		}
		return []loom.Part{loom.Text(c.Text)}
	}
	parts := make([]loom.Part, 0, len(c.Parts))
	for _, p := range c.Parts {
		switch p.Type {
		case "input_text", "output_text", "text":
			parts = append(parts, loom.Text(p.text()))
		case "refusal":
			parts = append(parts, loom.Text(p.Refusal))
		case "input_image":
			m := &loom.Media{Detail: p.Detail, FileID: p.FileID}
			if mime, data, ok := wire.ParseDataURL(p.ImageURL); ok {
				m.MIMEType, m.Data = mime, data
			} else {
				m.URL = p.ImageURL
			}
			parts = append(parts, loom.Part{Kind: loom.PartImage, Media: m})
		case "input_file":
			m := &loom.Media{FileID: p.FileID, Filename: p.Filename, URL: p.FileURL}
			if mime, data, ok := wire.ParseDataURL(p.FileData); ok {
				m.MIMEType, m.Data = mime, data
			} else if p.FileData != "" {
				m.MIMEType, m.Data = "application/pdf", p.FileData
			}
			parts = append(parts, loom.Part{Kind: loom.PartFile, Media: m})
		default:
			lost.Add(p.Type)
		}
	}
	return parts
}

// EncodeRequest renders req as a Responses request body. The request does
// not ask OpenAI to store the response, and asks for encrypted reasoning
// so that the conversation can continue without stored state.
func (API) EncodeRequest(r *loom.Request, opts *loom.Options) ([]byte, error) {
	w := Request{
		Model:             opts.ModelOr(r.Model),
		MaxOutputTokens:   r.MaxTokens,
		Temperature:       r.Temperature,
		TopP:              r.TopP,
		Stream:            r.Stream,
		User:              r.User,
		ParallelToolCalls: r.ParallelToolCalls,
		Store:             new(false),
		Input:             Input{Items: []Item{}},
	}
	if r.TopK != nil {
		if err := opts.Lose("top_k"); err != nil {
			return nil, err
		}
	}
	if len(r.Stop) > 0 {
		if err := opts.Lose("stop sequences"); err != nil {
			return nil, err
		}
	}
	if rs := r.Reasoning; rs != nil {
		if rs.Disabled {
			// Left out, the upstream would think at its default effort.
			w.Reasoning = &Reasoning{Effort: "none"}
		} else {
			w.Reasoning = &Reasoning{Effort: rs.Level(), Summary: "auto"}
			w.Include = []string{"reasoning.encrypted_content"}
		}
	}
	if f := r.Format; f != nil {
		switch f.Kind {
		case loom.FormatJSON:
			w.Text = &TextConfig{Format: &Format{Type: "json_object"}}
		case loom.FormatJSONSchema:
			n := f.Name
			if n == "" {
				n = "response"
			}
			w.Text = &TextConfig{Format: &Format{Type: "json_schema", Name: n, Schema: f.Schema, Strict: f.Strict}}
		}
	}
	for _, t := range r.Tools {
		params := t.Parameters
		if len(params) == 0 {
			params = jsontext.Value(`{"type":"object","properties":{}}`)
		}
		w.Tools = append(w.Tools, Tool{Type: "function", Name: t.Name, Description: t.Description, Parameters: params, Strict: new(t.Strict != nil && *t.Strict)})
	}
	ws := r.WebSearch
	if ws != nil {
		w.Tools = append(w.Tools, encodeSearchTool(ws))
		w.Include = append(w.Include, sourcesInclude)
	}
	if tc := r.ToolChoice; ws != nil && ws.Required && (tc == nil || tc.Mode == loom.ToolAuto || tc.Mode == loom.ToolRequired) {
		if len(r.Tools) == 0 {
			w.ToolChoice = jsontext.Value(`"required"`)
		} else {
			w.ToolChoice = jsontext.Value(`{"type":"web_search"}`)
		}
	} else if tc != nil {
		switch tc.Mode {
		case loom.ToolAuto:
			w.ToolChoice = jsontext.Value(`"auto"`)
		case loom.ToolNone:
			w.ToolChoice = jsontext.Value(`"none"`)
		case loom.ToolRequired:
			w.ToolChoice = jsontext.Value(`"required"`)
		case loom.ToolNamed:
			w.ToolChoice, _ = wire.Marshal(struct {
				Type string `json:"type"`
				Name string `json:"name"`
			}{"function", tc.Name})
		}
	}
	var instructions strings.Builder
	for _, p := range r.System {
		if p.Kind == loom.PartText {
			if instructions.Len() > 0 {
				instructions.WriteString("\n\n")
			}
			instructions.WriteString(p.Text)
		} else if err := opts.Lose("system " + p.Kind.String()); err != nil {
			return nil, err
		}
	}
	w.Instructions = instructions.String()
	for _, m := range r.Messages {
		items, err := encodeMessage(m, opts)
		if err != nil {
			return nil, err
		}
		w.Input.Items = append(w.Input.Items, items...)
	}
	if err := opts.LoseExtra(name, r.Extra); err != nil {
		return nil, err
	}
	if ws != nil && ws.MaxUses > 0 {
		w.Extra = map[string]jsontext.Value{}
		w.Extra["max_tool_calls"], _ = wire.Marshal(ws.MaxUses)
	}
	if extra := r.Extra.For(name); len(extra) > 0 {
		if w.Extra == nil {
			w.Extra = make(map[string]jsontext.Value, len(extra))
		}
		for k, v := range extra {
			if k == serverToolsKey {
				var server []Tool
				if err := json.Unmarshal(v, &server); err == nil {
					w.Tools = append(w.Tools, server...)
				}
				continue
			}
			if jsonx.IsLost(k) {
				continue
			}
			w.Extra[k] = v
		}
	}
	return wire.Marshal(&w)
}

func encodeMessage(m loom.Message, opts *loom.Options) ([]Item, error) {
	var items []Item
	if m.Role == loom.RoleAssistant {
		var text []Part
		flush := func() {
			if len(text) > 0 {
				items = append(items, Item{Type: "message", Role: "assistant", Content: Content{Parts: text}})
				text = nil
			}
		}
		for _, p := range m.Parts {
			switch p.Kind {
			case loom.PartText:
				t := p.Text
				text = append(text, Part{Type: "output_text", Text: &t, Annotations: []jsontext.Value{}})
			case loom.PartThinking, loom.PartRedactedThinking:
				v, ok := p.Signature.For(name)
				if !ok {
					continue
				}
				flush()
				id, enc := splitSig(v)
				it := Item{Type: "reasoning", ID: id, EncryptedContent: enc, Summary: []Part{}}
				if p.Text != "" {
					t := p.Text
					it.Summary = []Part{{Type: "summary_text", Text: &t}}
				}
				items = append(items, it)
			case loom.PartToolCall:
				flush()
				args := wire.ArgsString(p.ToolCall.Args)
				items = append(items, Item{Type: "function_call", CallID: p.ToolCall.ID, Name: p.ToolCall.Name, Arguments: &args})
			default:
				if err := opts.Lose("assistant " + p.Kind.String()); err != nil {
					return nil, err
				}
			}
		}
		flush()
		return items, nil
	}
	var rest []loom.Part
	for _, p := range m.Parts {
		if p.Kind != loom.PartToolResult {
			rest = append(rest, p)
			continue
		}
		res := p.ToolResult
		var out jsontext.Value
		if len(res.Content) == 1 && res.Content[0].Kind == loom.PartText || len(res.Content) == 0 {
			s := ""
			if len(res.Content) == 1 {
				s = res.Content[0].Text
			}
			out, _ = wire.Marshal(s)
		} else {
			parts, err := encodeContent(res.Content, opts)
			if err != nil {
				return nil, err
			}
			out, _ = wire.Marshal(parts)
		}
		items = append(items, Item{Type: "function_call_output", CallID: res.CallID, Output: out})
	}
	if len(rest) > 0 {
		parts, err := encodeContent(rest, opts)
		if err != nil {
			return nil, err
		}
		items = append(items, Item{Type: "message", Role: "user", Content: Content{Parts: parts}})
	}
	return items, nil
}

func encodeContent(parts []loom.Part, opts *loom.Options) ([]Part, error) {
	out := make([]Part, 0, len(parts))
	for _, p := range parts {
		switch p.Kind {
		case loom.PartText:
			t := p.Text
			out = append(out, Part{Type: "input_text", Text: &t})
		case loom.PartImage:
			m := p.Media
			part := Part{Type: "input_image", Detail: m.Detail, FileID: m.FileID}
			if part.Detail == "" {
				part.Detail = "auto"
			}
			switch {
			case m.Data != "":
				part.ImageURL, part.FileID = wire.DataURL(m.MIMEType, m.Data), ""
			case m.URL != "":
				part.ImageURL, part.FileID = m.URL, ""
			}
			out = append(out, part)
		case loom.PartFile:
			m := p.Media
			if wire.IsAudio(m.MIMEType) {
				if err := opts.Lose("audio input"); err != nil {
					return nil, err
				}
				continue
			}
			part := Part{Type: "input_file", Filename: m.Filename, FileID: m.FileID}
			switch {
			case m.Data != "":
				part.FileData, part.FileID = wire.DataURL(m.MIMEType, m.Data), ""
				if part.Filename == "" {
					part.Filename = "document"
				}
			case m.URL != "":
				part.FileURL, part.FileID = m.URL, ""
			}
			out = append(out, part)
		default:
			if err := opts.Lose("user " + p.Kind.String()); err != nil {
				return nil, err
			}
		}
	}
	return out, nil
}

// PrepareRequest returns body unchanged.
func (API) PrepareRequest(body []byte) ([]byte, error) { return body, nil }
