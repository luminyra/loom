package loom

import "strings"

// InterruptedResult is the text of the result PairToolCalls gives a tool
// call that the conversation left unanswered.
const InterruptedResult = "The tool call was interrupted and returned no result."

// PairToolCalls returns the conversation in the shape strict providers
// require of tool use: the results of an assistant message's calls form the
// next user message, in the order of the calls and ahead of any other
// content, even when the client sent them over several messages or out of
// order. A call left unanswered before the conversation moves on gets an
// error result reading [InterruptedResult]; a second result for one call is
// dropped; a result whose call is not in the preceding assistant message
// becomes text. Results get the called function's name when they lack it.
// An assistant message with nothing but thinking, as an interrupted stream
// leaves, is dropped. The messages of msgs are not modified.
//
// [TranslateRequest] applies it to every translated request.
func PairToolCalls(msgs []Message) []Message {
	p := pairer{out: make([]Message, 0, len(msgs)), index: map[string]int{}, answered: map[string]bool{}}
	for _, m := range msgs {
		if m.Role == RoleAssistant {
			if onlyThinking(m.Parts) {
				continue
			}
			p.close(false)
			p.out = append(p.out, m)
			for _, part := range m.Parts {
				if part.Kind != PartToolCall || part.ToolCall.ID == "" {
					continue
				}
				if _, dup := p.index[part.ToolCall.ID]; !dup {
					p.index[part.ToolCall.ID] = len(p.calls)
					p.calls = append(p.calls, part.ToolCall.ID)
					p.names = append(p.names, part.ToolCall.Name)
				}
			}
			if len(p.calls) > 0 {
				p.results = map[string]Part{}
			}
			continue
		}
		p.user(m.Parts)
	}
	p.close(true)
	return p.out
}

type pairer struct {
	out      []Message
	calls    []string       // IDs of the open exchange's calls, in order
	index    map[string]int // where calls has an ID
	names    []string
	results  map[string]Part
	rest     []Part
	answered map[string]bool
}

func (p *pairer) user(parts []Part) {
	var rest []Part
	for _, part := range parts {
		if part.Kind != PartToolResult {
			rest = append(rest, part)
			continue
		}
		id := part.ToolResult.CallID
		if i, ok := p.index[id]; ok {
			if _, dup := p.results[id]; !dup {
				if part.ToolResult.Name == "" {
					r := *part.ToolResult
					r.Name = p.names[i]
					part.ToolResult = &r
				}
				p.results[id] = part
				p.answered[id] = true
			}
			continue
		}
		if p.answered[id] && id != "" {
			continue
		}
		rest = append(rest, orphan(part.ToolResult))
	}
	if len(p.calls) == 0 {
		if len(rest) > 0 {
			p.out = append(p.out, Message{Role: RoleUser, Parts: rest})
		}
		return
	}
	p.rest = append(p.rest, rest...)
	if len(rest) > 0 || len(p.results) == len(p.calls) {
		p.close(false)
	}
}

// close ends the open exchange. At the end of the conversation unanswered
// calls stay unanswered.
func (p *pairer) close(final bool) {
	if len(p.calls) == 0 {
		return
	}
	parts := make([]Part, 0, len(p.calls)+len(p.rest))
	for i, id := range p.calls {
		if r, ok := p.results[id]; ok {
			parts = append(parts, r)
		} else if !final {
			parts = append(parts, Part{Kind: PartToolResult, ToolResult: &ToolResult{
				CallID: id, Name: p.names[i], Content: []Part{Text(InterruptedResult)}, IsError: true,
			}})
			p.answered[id] = true
		}
	}
	parts = append(parts, p.rest...)
	if len(parts) > 0 {
		p.out = append(p.out, Message{Role: RoleUser, Parts: parts})
	}
	p.calls, p.names, p.results, p.rest = nil, nil, nil, nil
	p.index = map[string]int{}
}

func onlyThinking(parts []Part) bool {
	for _, p := range parts {
		if p.Kind != PartThinking && p.Kind != PartRedactedThinking {
			return false
		}
	}
	return len(parts) > 0
}

// orphan renders a result without a call as text.
func orphan(r *ToolResult) Part {
	var b strings.Builder
	b.WriteString("[result of tool call")
	if r.CallID != "" {
		b.WriteString(" " + r.CallID)
	}
	b.WriteString("]")
	for _, c := range r.Content {
		if c.Kind == PartText {
			b.WriteString("\n" + c.Text)
		}
	}
	return Text(b.String())
}
