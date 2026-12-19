package anthropic

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"slices"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/wire"
)

// DecodeRequest parses a Messages request body.
func (Messages) DecodeRequest(body []byte) (*loom.Request, error) {
	var w Request
	if err := json.Unmarshal(body, &w); err != nil {
		return nil, loom.Malformed(err)
	}
	r := &loom.Request{
		Model:       w.Model,
		MaxTokens:   w.MaxTokens,
		Temperature: w.Temperature,
		TopP:        w.TopP,
		TopK:        w.TopK,
		Stop:        w.StopSequences,
		Stream:      w.Stream,
	}
	if w.Metadata != nil {
		r.User = w.Metadata.UserID
	}
	if w.System.Blocks != nil {
		r.System = decodeBlocks(w.System.Blocks)
	} else if w.System.Text != "" {
		r.System = []loom.Part{loom.Text(w.System.Text)}
	}
	if t := w.Thinking; t != nil {
		switch t.Type {
		case "enabled":
			r.Reasoning = &loom.Reasoning{BudgetTokens: t.BudgetTokens}
		case "disabled":
			r.Reasoning = &loom.Reasoning{Disabled: true}
		default:
			r.Reasoning = &loom.Reasoning{}
		}
	}
	if f := w.OutputFormat; f != nil && f.Type == "json_schema" {
		r.Format = &loom.Format{Kind: loom.FormatJSONSchema, Schema: f.Schema}
	}
	var server []Tool
	searchName := ""
	for _, t := range w.Tools {
		if isSearchTool(t) {
			if r.WebSearch == nil {
				r.WebSearch, searchName = decodeSearchTool(t), t.Name
			}
			continue
		}
		if t.Type != "" && t.Type != "custom" {
			server = append(server, t)
			continue
		}
		r.Tools = append(r.Tools, loom.Tool{Name: t.Name, Description: t.Description, Parameters: t.InputSchema, Cache: decodeCache(t.CacheControl)})
	}
	if tc := w.ToolChoice; tc != nil {
		switch tc.Type {
		case "auto":
			r.ToolChoice = &loom.ToolChoice{Mode: loom.ToolAuto}
		case "any":
			r.ToolChoice = &loom.ToolChoice{Mode: loom.ToolRequired}
		case "none":
			r.ToolChoice = &loom.ToolChoice{Mode: loom.ToolNone}
		case "tool":
			r.ToolChoice = &loom.ToolChoice{Mode: loom.ToolNamed, Name: tc.Name}
		}
		if tc.DisableParallelToolUse {
			r.ParallelToolCalls = new(false)
		}
		only := len(r.Tools) == 0 && len(server) == 0
		if ws := r.WebSearch; ws != nil && ((tc.Type == "tool" && tc.Name == searchName) || (tc.Type == "any" && only)) {
			ws.Required, r.ToolChoice = true, nil
		}
	}
	for _, m := range w.Messages {
		role := loom.RoleUser
		if m.Role == "assistant" {
			role = loom.RoleAssistant
		}
		var parts []loom.Part
		if m.Content.Blocks != nil {
			parts = decodeBlocks(m.Content.Blocks)
		} else if m.Content.Text != "" {
			parts = []loom.Part{loom.Text(m.Content.Text)}
		}
		r.Messages = append(r.Messages, loom.Message{Role: role, Parts: parts})
	}
	extra := w.Extra
	if len(server) > 0 {
		// Server tools have no neutral form; keep them for a same-dialect
		// encoder, which appends them to the tools.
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

// serverToolsKey keeps server tools in Extra under a name that no request
// member has.
const serverToolsKey = " server tools"

func decodeCache(c *CacheControl) *loom.Cache {
	if c == nil {
		return nil
	}
	return &loom.Cache{TTL: c.TTL}
}

func encodeCache(c *loom.Cache) *CacheControl {
	if c == nil {
		return nil
	}
	return &CacheControl{Type: "ephemeral", TTL: c.TTL}
}

func decodeBlocks(blocks []Block) []loom.Part {
	parts := make([]loom.Part, 0, len(blocks))
	for _, b := range blocks {
		var p loom.Part
		switch b.Type {
		case "text":
			p = loom.Text(b.Text)
			p.Citations = decodeCitations(b)
		case "image", "document":
			p.Kind = loom.PartImage
			if b.Type == "document" {
				p.Kind = loom.PartFile
			}
			p.Media = &loom.Media{Filename: b.Title}
			if s := b.Source; s != nil {
				switch s.Type {
				case "base64":
					p.Media.MIMEType, p.Media.Data = s.MediaType, s.Data
				case "url":
					p.Media.URL = s.URL
				case "file":
					p.Media.FileID = s.FileID
				case "text":
					p = loom.Text(s.Data)
				}
			}
		case "server_tool_use":
			if b.Name == searchTool {
				p = loom.Part{Kind: loom.PartWebSearch, Search: &loom.Search{ID: b.ID, Query: searchQuery(b.Input)}}
				break
			}
			p = loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: b.ID, Name: b.Name, Args: b.Input}}
		case searchResult:
			if i := slices.IndexFunc(parts, func(q loom.Part) bool { return q.Kind == loom.PartWebSearch && q.Search.ID == b.ToolUseID }); i >= 0 {
				fillSearch(parts[i].Search, b.Content)
				continue
			}
			p = loom.Part{Kind: loom.PartWebSearch, Search: &loom.Search{ID: b.ToolUseID}}
			fillSearch(p.Search, b.Content)
		case "tool_use":
			p = loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: b.ID, Name: b.Name, Args: b.Input}}
		case "tool_result":
			res := &loom.ToolResult{CallID: b.ToolUseID, IsError: b.IsError}
			if c := b.Content; c != nil {
				if c.Blocks != nil {
					res.Content = decodeBlocks(c.Blocks)
				} else if c.Text != "" {
					res.Content = []loom.Part{loom.Text(c.Text)}
				}
			}
			p = loom.Part{Kind: loom.PartToolResult, ToolResult: res}
		case "thinking":
			p.Kind = loom.PartThinking
			if b.Thinking != nil {
				p.Text = *b.Thinking
			}
			if b.Signature != nil {
				p.Signature = loom.ParseSignature(name, *b.Signature)
			}
		case "redacted_thinking":
			p = loom.Part{Kind: loom.PartRedactedThinking, Signature: loom.ParseSignature(name, b.Data)}
		default:
			continue
		}
		p.Cache = decodeCache(b.CacheControl)
		parts = append(parts, p)
	}
	return parts
}

// EncodeRequest renders req as a Messages request body. Consecutive
// messages of one role are merged, tool results move to the front of their
// message, and max_tokens is set, since Anthropic requires all three.
func (Messages) EncodeRequest(r *loom.Request, opts *loom.Options) ([]byte, error) {
	w := Request{
		Model:         opts.ModelOr(r.Model),
		MaxTokens:     r.MaxTokens,
		Temperature:   r.Temperature,
		TopP:          r.TopP,
		TopK:          r.TopK,
		StopSequences: r.Stop,
		Stream:        r.Stream,
		Messages:      []Message{},
	}
	if w.MaxTokens == 0 {
		w.MaxTokens = opts.DefaultMaxTokens()
	}
	if r.User != "" {
		w.Metadata = &Metadata{UserID: r.User}
	}
	if rs := r.Reasoning; rs != nil {
		if rs.Disabled {
			w.Thinking = &Thinking{Type: "disabled"}
		} else {
			budget := max(rs.Budget(), 1024)
			if w.MaxTokens <= budget {
				w.MaxTokens = budget + opts.DefaultMaxTokens()
			}
			w.Thinking = &Thinking{Type: "enabled", BudgetTokens: budget}
			// Thinking requires the default sampling.
			if w.Temperature != nil || w.TopK != nil {
				if err := opts.Lose("sampling with thinking"); err != nil {
					return nil, err
				}
				w.Temperature, w.TopK = nil, nil
			}
		}
	}
	if f := r.Format; f != nil {
		if f.Kind == loom.FormatJSONSchema && len(f.Schema) > 0 {
			w.OutputFormat = &OutputFormat{Type: "json_schema", Schema: f.Schema}
		} else if err := opts.Lose("json mode"); err != nil {
			return nil, err
		}
	}
	if len(r.System) > 0 {
		blocks, err := encodeParts(r.System, opts)
		if err != nil {
			return nil, err
		}
		if len(blocks) == 1 && blocks[0].Type == "text" && blocks[0].CacheControl == nil {
			w.System.Text = blocks[0].Text
		} else {
			w.System.Blocks = blocks
		}
	}
	for _, t := range r.Tools {
		schema := t.Parameters
		if len(schema) == 0 {
			schema = jsontext.Value(`{"type":"object"}`)
		}
		w.Tools = append(w.Tools, Tool{Name: t.Name, Description: t.Description, InputSchema: schema, CacheControl: encodeCache(t.Cache)})
	}
	forced := false
	if ws := r.WebSearch; ws != nil {
		w.Tools = append(w.Tools, encodeSearchTool(ws))
		if tc := r.ToolChoice; ws.Required && (tc == nil || tc.Mode == loom.ToolAuto || tc.Mode == loom.ToolRequired) {
			if w.Thinking != nil && w.Thinking.Type == "enabled" {
				if err := opts.Lose("forced web search with thinking"); err != nil {
					return nil, err
				}
			} else {
				forced = true
				w.ToolChoice = &ToolChoice{Type: "tool", Name: searchTool}
				if r.ParallelToolCalls != nil && !*r.ParallelToolCalls {
					w.ToolChoice.DisableParallelToolUse = true
				}
			}
		}
	}
	if tc := r.ToolChoice; !forced && (tc != nil || (r.ParallelToolCalls != nil && !*r.ParallelToolCalls)) {
		c := &ToolChoice{Type: "auto"}
		if tc != nil {
			switch tc.Mode {
			case loom.ToolNone:
				c.Type = "none"
			case loom.ToolRequired:
				c.Type = "any"
			case loom.ToolNamed:
				c.Type, c.Name = "tool", tc.Name
			}
		}
		if r.ParallelToolCalls != nil && !*r.ParallelToolCalls && c.Type != "none" {
			c.DisableParallelToolUse = true
		}
		w.ToolChoice = c
	}
	for _, m := range r.Messages {
		blocks, err := encodeParts(m.Parts, opts)
		if err != nil {
			return nil, err
		}
		if len(blocks) == 0 {
			continue
		}
		role := "user"
		if m.Role == loom.RoleAssistant {
			role = "assistant"
		}
		if n := len(w.Messages); n > 0 && w.Messages[n-1].Role == role {
			w.Messages[n-1].Content.Blocks = append(w.Messages[n-1].Content.Blocks, blocks...)
			continue
		}
		w.Messages = append(w.Messages, Message{Role: role, Content: Content{Blocks: blocks}})
	}
	for i := range w.Messages {
		if w.Messages[i].Role == "user" {
			resultsFirst(w.Messages[i].Content.Blocks)
		}
	}
	if w.Thinking != nil && w.Thinking.Type == "enabled" && !signedToolLoop(w.Messages) {
		// Anthropic rejects thinking when the assistant turn that called
		// the tools lost its signed thinking, as history from another
		// model or client has.
		if err := opts.Lose("thinking without signed history"); err != nil {
			return nil, err
		}
		w.Thinking = nil
	}
	if err := opts.LoseExtra(name, r.Extra); err != nil {
		return nil, err
	}
	if extra := r.Extra.For(name); len(extra) > 0 {
		w.Extra = make(map[string]jsontext.Value, len(extra))
		for k, v := range extra {
			if k == serverToolsKey {
				var server []Tool
				if err := json.Unmarshal(v, &server); err == nil {
					w.Tools = append(w.Tools, server...)
				}
				continue
			}
			w.Extra[k] = v
		}
	}
	return wire.Marshal(&w)
}

// resultsFirst moves tool results ahead of the other blocks, keeping order.
func resultsFirst(blocks []Block) {
	n := 0
	for i := range blocks {
		if blocks[i].Type == "tool_result" {
			b := blocks[i]
			copy(blocks[n+1:i+1], blocks[n:i])
			blocks[n] = b
			n++
		}
	}
}

func encodeParts(parts []loom.Part, opts *loom.Options) ([]Block, error) {
	blocks := make([]Block, 0, len(parts))
	for _, p := range parts {
		var b Block
		switch p.Kind {
		case loom.PartText:
			if p.Text == "" {
				continue
			}
			b = Block{Type: "text", Text: p.Text}
		case loom.PartImage, loom.PartFile:
			b.Type = "image"
			if p.Kind == loom.PartFile {
				b.Type = "document"
				b.Title = p.Media.Filename
			}
			m := p.Media
			switch {
			case m.Data != "":
				b.Source = &Source{Type: "base64", MediaType: m.MIMEType, Data: m.Data}
			case m.URL != "":
				b.Source = &Source{Type: "url", URL: m.URL}
			case m.FileID != "":
				b.Source = &Source{Type: "file", FileID: m.FileID}
			default:
				continue
			}
		case loom.PartToolCall:
			b = Block{Type: "tool_use", ID: toolID(p.ToolCall.ID), Name: p.ToolCall.Name, Input: objectArgs(p.ToolCall.Args)}
		case loom.PartToolResult:
			res := p.ToolResult
			inner, err := encodeParts(res.Content, opts)
			if err != nil {
				return nil, err
			}
			c := &Content{Blocks: inner}
			if len(inner) == 1 && inner[0].Type == "text" {
				c = &Content{Text: inner[0].Text}
			} else if len(inner) == 0 {
				c = nil
			}
			b = Block{Type: "tool_result", ToolUseID: toolID(res.CallID), Content: c, IsError: res.IsError}
		case loom.PartThinking:
			sig, ok := p.Signature.For(name)
			if !ok {
				// Anthropic rejects thinking without its own signature;
				// earlier turns' thinking may be left out.
				continue
			}
			b = Block{Type: "thinking", Thinking: &p.Text, Signature: &sig}
		case loom.PartRedactedThinking:
			data, ok := p.Signature.For(name)
			if !ok {
				continue
			}
			b = Block{Type: "redacted_thinking", Data: data}
		default:
			continue
		}
		b.CacheControl = encodeCache(p.Cache)
		blocks = append(blocks, b)
	}
	return blocks, nil
}

// objectArgs returns arguments as a JSON object, as tool_use input must be.
func objectArgs(v jsontext.Value) jsontext.Value {
	if v.Kind() == '{' {
		return v
	}
	if len(v) == 0 {
		return jsontext.Value("{}")
	}
	b, _ := wire.Marshal(map[string]jsontext.Value{"value": v})
	return b
}

// toolID returns id with the characters Anthropic does not accept in tool
// IDs replaced.
func toolID(id string) string {
	if id == "" {
		return wire.ID("toolu_", "empty")
	}
	return strings.Map(func(r rune) rune {
		if r == '_' || r == '-' || ('a' <= r && r <= 'z') || ('A' <= r && r <= 'Z') || ('0' <= r && r <= '9') {
			return r
		}
		return '_'
	}, id)
}

// PrepareRequest returns body unchanged.
func (Messages) PrepareRequest(body []byte) ([]byte, error) { return body, nil }

// signedToolLoop reports whether the last assistant message, when it calls
// tools, starts with a thinking block, as Anthropic requires with thinking
// enabled.
func signedToolLoop(msgs []Message) bool {
	for _, msg := range slices.Backward(msgs) {
		if msg.Role != "assistant" {
			continue
		}
		blocks := msg.Content.Blocks
		calls := false
		for _, b := range blocks {
			calls = calls || b.Type == "tool_use"
		}
		if !calls {
			return true
		}
		return blocks[0].Type == "thinking" || blocks[0].Type == "redacted_thinking"
	}
	return true
}
