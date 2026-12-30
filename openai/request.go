package openai

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"maps"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/jsonx"
	"github.com/luminyra/loom/internal/wire"
)

// DecodeRequest parses a Chat Completions request body.
func (Chat) DecodeRequest(body []byte) (*loom.Request, error) {
	if err := jsonx.CheckDepth(body); err != nil {
		return nil, loom.Malformed(err)
	}
	var w Request
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	r := &loom.Request{
		Model:             w.Model,
		Stream:            w.Stream,
		User:              w.User,
		Temperature:       w.Temperature,
		TopP:              w.TopP,
		TopK:              w.TopK,
		ParallelToolCalls: w.ParallelToolCalls,
		MaxTokens:         max(w.MaxCompletionTokens, w.MaxTokens),
	}
	stop, err := decodeStop(w.Stop)
	if err != nil {
		return nil, err
	}
	r.Stop = stop
	switch w.ReasoningEffort {
	case "":
	case "none":
		r.Reasoning = &loom.Reasoning{Disabled: true}
	default:
		r.Reasoning = &loom.Reasoning{Effort: w.ReasoningEffort}
	}
	if f := w.ResponseFormat; f != nil {
		switch f.Type {
		case "json_object":
			r.Format = &loom.Format{Kind: loom.FormatJSON}
		case "json_schema":
			r.Format = &loom.Format{Kind: loom.FormatJSONSchema}
			if s := f.JSONSchema; s != nil {
				r.Format.Name, r.Format.Schema, r.Format.Strict = s.Name, s.Schema, s.Strict
			}
		}
	}
	for _, t := range w.Tools {
		if t.Type != "function" && t.Type != "" {
			continue
		}
		r.Tools = append(r.Tools, loom.Tool{Name: t.Function.Name, Description: t.Function.Description, Parameters: t.Function.Parameters, Strict: t.Function.Strict})
	}
	if r.ToolChoice, err = decodeToolChoice(w.ToolChoice); err != nil {
		return nil, err
	}
	if o := w.WebSearchOptions; o != nil {
		r.WebSearch = &loom.WebSearch{ContextSize: o.SearchContextSize}
		if l := o.UserLocation; l != nil && l.Approximate != nil {
			a := l.Approximate
			r.WebSearch.Location = &loom.Location{Country: a.Country, Region: a.Region, City: a.City, Timezone: a.Timezone}
		}
	}
	var lost jsonx.Lost
	for _, m := range w.Messages {
		switch m.Role {
		case "system", "developer":
			r.System = append(r.System, decodeContent(m.Content, &lost)...)
		case "user":
			r.Messages = append(r.Messages, loom.Message{Role: loom.RoleUser, Parts: decodeContent(m.Content, &lost)})
		case "assistant":
			var parts []loom.Part
			if t := m.ReasoningContent + m.Reasoning; t != "" {
				parts = append(parts, loom.Part{Kind: loom.PartThinking, Text: t})
			}
			parts = append(parts, decodeContent(m.Content, &lost)...)
			if m.Refusal != "" {
				parts = append(parts, loom.Text(m.Refusal))
			}
			for _, c := range m.ToolCalls {
				parts = append(parts, loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: c.ID, Name: c.Function.Name, Args: wire.ParseArgs(c.Function.Arguments)}})
			}
			r.Messages = append(r.Messages, loom.Message{Role: loom.RoleAssistant, Parts: parts})
		case "tool":
			part := loom.Part{Kind: loom.PartToolResult, ToolResult: &loom.ToolResult{CallID: m.ToolCallID, Content: decodeContent(m.Content, &lost)}}
			if n := len(r.Messages); n > 0 && holdsResults(r.Messages[n-1]) {
				r.Messages[n-1].Parts = append(r.Messages[n-1].Parts, part)
			} else {
				r.Messages = append(r.Messages, loom.Message{Role: loom.RoleUser, Parts: []loom.Part{part}})
			}
		default:
			lost.Add(m.Role + " message")
		}
	}
	if extra := lost.Into(w.Extra); len(extra) > 0 {
		r.Extra = loom.Extra{Dialect: name, Members: extra}
	}
	return r, nil
}

// holdsResults reports a message made of the results of tools, which hold
// nothing else: the first part tells.
func holdsResults(m loom.Message) bool {
	return m.Role == loom.RoleUser && len(m.Parts) > 0 && m.Parts[0].Kind == loom.PartToolResult
}

func decodeStop(v jsontext.Value) ([]string, error) {
	switch v.Kind() {
	case 0, 'n':
		return nil, nil
	case '"':
		var s string
		if err := json.Unmarshal(v, &s); err != nil {
			return nil, loom.Malformed(err)
		}
		return []string{s}, nil
	}
	var s []string
	if err := json.Unmarshal(v, &s); err != nil {
		return nil, loom.Malformed(err)
	}
	return s, nil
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
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(v, &o); err != nil {
		return nil, loom.Malformed(err)
	}
	return &loom.ToolChoice{Mode: loom.ToolNamed, Name: o.Function.Name}, nil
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
		case "text", "input_text", "output_text":
			parts = append(parts, loom.Text(p.Text))
		case "refusal":
			parts = append(parts, loom.Text(p.Refusal))
		case "image_url":
			if p.ImageURL == nil {
				continue
			}
			m := &loom.Media{Detail: p.ImageURL.Detail}
			if mime, data, ok := wire.ParseDataURL(p.ImageURL.URL); ok {
				m.MIMEType, m.Data = mime, data
			} else {
				m.URL = p.ImageURL.URL
			}
			parts = append(parts, loom.Part{Kind: loom.PartImage, Media: m})
		case "file":
			if p.File == nil {
				continue
			}
			m := &loom.Media{FileID: p.File.FileID, Filename: p.File.Filename}
			if mime, data, ok := wire.ParseDataURL(p.File.FileData); ok {
				m.MIMEType, m.Data = mime, data
			} else if p.File.FileData != "" {
				m.MIMEType, m.Data = "application/pdf", p.File.FileData
			}
			parts = append(parts, loom.Part{Kind: loom.PartFile, Media: m})
		case "input_audio":
			var a inputAudio
			if json.Unmarshal(p.InputAudio, &a) != nil || a.Data == "" || a.Format == "" {
				lost.Add(p.Type)
				continue
			}
			parts = append(parts, loom.Part{Kind: loom.PartFile, Media: &loom.Media{MIMEType: "audio/" + a.Format, Data: a.Data}})
		default:
			lost.Add(p.Type)
		}
	}
	return parts
}

// inputAudio is the content of an input_audio part.
type inputAudio struct {
	Data   string `json:"data"`
	Format string `json:"format"`
}

// audioPart renders inline audio, of which the API takes WAV and MP3.
func audioPart(m *loom.Media) (ContentPart, bool) {
	a := inputAudio{Data: m.Data}
	mime, _, _ := strings.Cut(strings.ToLower(m.MIMEType), ";")
	switch mime {
	case "audio/wav", "audio/x-wav", "audio/wave":
		a.Format = "wav"
	case "audio/mp3", "audio/mpeg":
		a.Format = "mp3"
	}
	if a.Data == "" || a.Format == "" {
		return ContentPart{}, false
	}
	v, _ := wire.Marshal(a)
	return ContentPart{Type: "input_audio", InputAudio: v}, true
}

// EncodeRequest renders req as a Chat Completions request body.
func (c Chat) EncodeRequest(r *loom.Request, opts *loom.Options) ([]byte, error) {
	w := Request{
		Model:             opts.ModelOr(r.Model),
		Stream:            r.Stream,
		User:              r.User,
		Temperature:       r.Temperature,
		TopP:              r.TopP,
		ParallelToolCalls: r.ParallelToolCalls,
		Messages:          []Message{},
	}
	if c.Compat {
		w.MaxTokens = r.MaxTokens
		w.TopK = r.TopK
	} else {
		w.MaxCompletionTokens = r.MaxTokens
		if r.TopK != nil {
			if err := opts.Lose("top_k"); err != nil {
				return nil, err
			}
		}
	}
	if r.Stream {
		w.StreamOptions = &StreamOptions{IncludeUsage: true}
	}
	if len(r.Stop) > 0 {
		w.Stop, _ = wire.Marshal(r.Stop)
	}
	if rs := r.Reasoning; rs != nil {
		// Disabled is "none": left out, the upstream would think at its default effort.
		if rs.Disabled {
			w.ReasoningEffort = "none"
		} else {
			w.ReasoningEffort = rs.Level()
		}
	}
	if f := r.Format; f != nil {
		switch f.Kind {
		case loom.FormatJSON:
			w.ResponseFormat = &ResponseFormat{Type: "json_object"}
		case loom.FormatJSONSchema:
			n := f.Name
			if n == "" {
				n = "response"
			}
			w.ResponseFormat = &ResponseFormat{Type: "json_schema", JSONSchema: &JSONSchema{Name: n, Schema: f.Schema, Strict: f.Strict}}
		}
	}
	for _, t := range r.Tools {
		w.Tools = append(w.Tools, Tool{Type: "function", Function: FunctionDef{Name: t.Name, Description: t.Description, Parameters: t.Parameters, Strict: t.Strict}})
	}
	if ws := r.WebSearch; ws != nil {
		o, err := encodeSearchOptions(ws, opts)
		if err != nil {
			return nil, err
		}
		w.WebSearchOptions = o
	}
	if tc := r.ToolChoice; tc != nil {
		switch tc.Mode {
		case loom.ToolAuto:
			w.ToolChoice = jsontext.Value(`"auto"`)
		case loom.ToolNone:
			w.ToolChoice = jsontext.Value(`"none"`)
		case loom.ToolRequired:
			w.ToolChoice = jsontext.Value(`"required"`)
		case loom.ToolNamed:
			w.ToolChoice, _ = wire.Marshal(newNamedChoice(tc.Name))
		}
	}
	if len(r.System) > 0 {
		content, err := c.encodeContent(r.System, opts)
		if err != nil {
			return nil, err
		}
		w.Messages = append(w.Messages, Message{Role: "system", Content: content})
	}
	for _, m := range r.Messages {
		if m.Role == loom.RoleAssistant {
			msg, err := c.encodeAssistant(m.Parts, opts)
			if err != nil {
				return nil, err
			}
			w.Messages = append(w.Messages, msg)
			continue
		}
		var rest []loom.Part
		for _, p := range m.Parts {
			if p.Kind != loom.PartToolResult {
				rest = append(rest, p)
				continue
			}
			content, err := c.encodeResult(p.ToolResult, opts)
			if err != nil {
				return nil, err
			}
			w.Messages = append(w.Messages, Message{Role: "tool", ToolCallID: p.ToolResult.CallID, Content: content})
		}
		if len(rest) > 0 {
			content, err := c.encodeContent(rest, opts)
			if err != nil {
				return nil, err
			}
			w.Messages = append(w.Messages, Message{Role: "user", Content: content})
		}
	}
	if err := opts.LoseExtra(name, r.Extra); err != nil {
		return nil, err
	}
	w.Extra = maps.Clone(r.Extra.For(name))
	maps.DeleteFunc(w.Extra, func(k string, _ jsontext.Value) bool { return jsonx.IsLost(k) })
	return wire.Marshal(&w)
}

func (c Chat) encodeAssistant(parts []loom.Part, opts *loom.Options) (Message, error) {
	msg := Message{Role: "assistant"}
	var text strings.Builder
	for _, p := range parts {
		switch p.Kind {
		case loom.PartText:
			text.WriteString(p.Text)
		case loom.PartThinking:
			if c.Compat {
				msg.ReasoningContent += p.Text
			}
		case loom.PartToolCall:
			msg.ToolCalls = append(msg.ToolCalls, ToolCall{ID: p.ToolCall.ID, Type: "function", Function: FunctionCall{Name: p.ToolCall.Name, Arguments: wire.ArgsString(p.ToolCall.Args)}})
		case loom.PartImage, loom.PartFile:
			if err := opts.Lose("assistant " + p.Kind.String()); err != nil {
				return msg, err
			}
		}
	}
	msg.Content.Text = text.String()
	return msg, nil
}

func (c Chat) encodeResult(r *loom.ToolResult, opts *loom.Options) (Content, error) {
	var text strings.Builder
	for _, p := range r.Content {
		if p.Kind == loom.PartText {
			text.WriteString(p.Text)
		} else if err := opts.Lose("tool result " + p.Kind.String()); err != nil {
			return Content{}, err
		}
	}
	s := text.String()
	if r.IsError && s == "" {
		s = "error"
	}
	return Content{Text: s}, nil
}

func (c Chat) encodeContent(parts []loom.Part, opts *loom.Options) (Content, error) {
	if len(parts) == 1 && parts[0].Kind == loom.PartText {
		return Content{Text: parts[0].Text}, nil
	}
	out := make([]ContentPart, 0, len(parts))
	for _, p := range parts {
		switch p.Kind {
		case loom.PartText:
			out = append(out, ContentPart{Type: "text", Text: p.Text})
		case loom.PartImage:
			m := p.Media
			url := m.URL
			if m.Data != "" {
				url = wire.DataURL(m.MIMEType, m.Data)
			}
			if url == "" {
				if err := opts.Lose("image file_id"); err != nil {
					return Content{}, err
				}
				continue
			}
			out = append(out, ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: url, Detail: m.Detail}})
		case loom.PartFile:
			m := p.Media
			if wire.IsAudio(m.MIMEType) {
				if audio, ok := audioPart(m); ok {
					out = append(out, audio)
				} else if err := opts.Lose("audio input"); err != nil {
					return Content{}, err
				}
				continue
			}
			f := &File{FileID: m.FileID, Filename: m.Filename}
			if m.Data != "" {
				f.FileData = wire.DataURL(m.MIMEType, m.Data)
				f.FileID = ""
			}
			if f.FileData == "" && f.FileID == "" {
				if err := opts.Lose("file url"); err != nil {
					return Content{}, err
				}
				continue
			}
			out = append(out, ContentPart{Type: "file", File: f})
		default:
			if err := opts.Lose("user " + p.Kind.String()); err != nil {
				return Content{}, err
			}
		}
	}
	return Content{Parts: out}, nil
}

// PrepareRequest asks a streamed request for usage in its last chunk, by
// setting stream_options.include_usage.
func (Chat) PrepareRequest(body []byte) ([]byte, error) {
	info, err := loom.Peek(body)
	if err != nil {
		return nil, err
	}
	if !info.Stream || info.IncludeUsage {
		return body, nil
	}
	so := map[string]jsontext.Value{}
	if start, end, ok, _ := jsonx.Member(body, "stream_options"); ok && jsontext.Value(body[start:end]).Kind() == '{' {
		if err := json.Unmarshal(body[start:end], &so); err != nil {
			return nil, loom.Malformed(err)
		}
	}
	so["include_usage"] = jsontext.Value("true")
	v, err := wire.Marshal(so)
	if err != nil {
		return nil, err
	}
	out, err := jsonx.Set(body, "stream_options", v)
	if err != nil {
		return nil, loom.Malformed(err)
	}
	return out, nil
}

type namedChoice struct {
	Type     string `json:"type"`
	Function struct {
		Name string `json:"name"`
	} `json:"function"`
}

func newNamedChoice(name string) namedChoice {
	c := namedChoice{Type: "function"}
	c.Function.Name = name
	return c
}

// encodeSearchOptions renders web search as web_search_options, which has
// no domain filters, search cap or forced search.
func encodeSearchOptions(ws *loom.WebSearch, opts *loom.Options) (*WebSearchOptions, error) {
	if len(ws.AllowedDomains)+len(ws.BlockedDomains) > 0 {
		if err := opts.Lose("web search domains"); err != nil {
			return nil, err
		}
	}
	if ws.MaxUses > 0 {
		if err := opts.Lose("web search max uses"); err != nil {
			return nil, err
		}
	}
	o := &WebSearchOptions{SearchContextSize: ws.ContextSize}
	if l := ws.Location; l != nil {
		o.UserLocation = &UserLocation{Type: "approximate", Approximate: &Approximate{Country: l.Country, Region: l.Region, City: l.City, Timezone: l.Timezone}}
	}
	return o, nil
}
