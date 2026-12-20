package openai

import (
	"bytes"
	"cmp"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"io"
	"strconv"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/wire"
	"github.com/luminyra/trans/sse"
)

// NewStreamDecoder returns a decoder of Chat Completions chunks.
func (Chat) NewStreamDecoder() loom.StreamDecoder { return &decoder{tool: -1, text: -1} }

type decoder struct {
	started bool
	open    loom.PartKind // kind of the open part, or 0
	index   int           // index of the open part
	next    int           // index of the next part
	tool    int           // wire index of the open tool call
	stopped bool
	done    bool
	usage   loom.Usage
	// text is the index of the latest text part, which started base code
	// points into the content; length counts the content so far.
	text, base, length int
}

func (d *decoder) Decode(e sse.Event, emit func(loom.Event) error) error {
	data := bytes.TrimSpace(e.Data)
	if d.done || len(data) == 0 {
		return nil
	}
	if string(data) == "[DONE]" {
		d.done = true
		return nil
	}
	var c Chunk
	if err := json.Unmarshal(data, &c); err != nil {
		return loom.Malformed(err)
	}
	if c.Error != nil {
		d.stopped = true
		d.done = true
		return emit(loom.Event{Kind: loom.EventError, Err: decodeErrorBody(0, *c.Error)})
	}
	if !d.started {
		d.started = true
		if err := emit(loom.Event{Kind: loom.EventStart, ID: c.ID, Model: c.Model, Created: c.Created}); err != nil {
			return err
		}
	}
	for _, ch := range c.Choices {
		if ch.Index != 0 {
			continue
		}
		if err := d.delta(ch.Delta, emit); err != nil {
			return err
		}
		if ch.FinishReason != nil && *ch.FinishReason != "" && !d.stopped {
			if err := d.close(emit); err != nil {
				return err
			}
			d.stopped = true
			if err := emit(loom.Event{Kind: loom.EventStop, Stop: decodeFinish(*ch.FinishReason), RawStop: *ch.FinishReason}); err != nil {
				return err
			}
		}
	}
	if c.Usage != nil {
		d.usage = decodeUsage(c.Usage)
		return emit(loom.Event{Kind: loom.EventUsage, Usage: d.usage})
	}
	return nil
}

func (d *decoder) delta(delta Delta, emit func(loom.Event) error) error {
	if t := delta.ReasoningContent + delta.Reasoning; t != "" {
		if err := d.ensure(loom.PartThinking, emit); err != nil {
			return err
		}
		if err := emit(loom.Event{Kind: loom.EventThinking, Index: d.index, Text: t}); err != nil {
			return err
		}
	}
	text := delta.Refusal
	if delta.Content != nil {
		text = *delta.Content + text
	}
	if text != "" {
		if d.open != loom.PartText {
			d.text, d.base = d.next, d.length
		}
		if err := d.ensure(loom.PartText, emit); err != nil {
			return err
		}
		d.length += wire.RuneLen(text)
		if err := emit(loom.Event{Kind: loom.EventText, Index: d.index, Text: text}); err != nil {
			return err
		}
	}
	for _, a := range delta.Annotations {
		if a.Type != "url_citation" || a.URLCitation == nil || d.text < 0 {
			continue
		}
		u := a.URLCitation
		c := loom.Citation{URL: u.URL, Title: u.Title, Start: u.StartIndex, End: u.EndIndex}
		if c.End > 0 {
			c.Start, c.End = max(0, c.Start-d.base), max(0, c.End-d.base)
		}
		if err := emit(loom.Event{Kind: loom.EventCitation, Index: d.text, Citation: &c}); err != nil {
			return err
		}
	}
	for _, tc := range delta.ToolCalls {
		i := d.tool
		if tc.Index != nil {
			i = *tc.Index
		}
		if d.open != loom.PartToolCall || i != d.tool || (tc.ID != "" && i == d.tool && tc.Index == nil) {
			if err := d.close(emit); err != nil {
				return err
			}
			d.tool = i
			d.open, d.index = loom.PartToolCall, d.next
			d.next++
			if err := emit(loom.Event{Kind: loom.EventPartStart, Index: d.index, Part: loom.PartToolCall, ID: tc.ID, Name: tc.Function.Name}); err != nil {
				return err
			}
		}
		if tc.Function.Arguments != "" {
			if err := emit(loom.Event{Kind: loom.EventArgs, Index: d.index, Text: tc.Function.Arguments}); err != nil {
				return err
			}
		}
	}
	return nil
}

func (d *decoder) ensure(kind loom.PartKind, emit func(loom.Event) error) error {
	if d.open == kind {
		return nil
	}
	if err := d.close(emit); err != nil {
		return err
	}
	d.open, d.index = kind, d.next
	d.next++
	return emit(loom.Event{Kind: loom.EventPartStart, Index: d.index, Part: kind})
}

func (d *decoder) close(emit func(loom.Event) error) error {
	if d.open == 0 {
		return nil
	}
	d.open = 0
	return emit(loom.Event{Kind: loom.EventPartStop, Index: d.index})
}

func (d *decoder) Close(emit func(loom.Event) error) error {
	if !d.done && !d.stopped {
		return loom.ErrTruncated
	}
	if err := d.close(emit); err != nil {
		return err
	}
	if !d.stopped && d.started {
		d.stopped = true
		return emit(loom.Event{Kind: loom.EventStop, Stop: loom.StopEnd})
	}
	return nil
}

// NewStreamEncoder returns an encoder of Chat Completions chunks. Thinking
// is sent as reasoning_content deltas. Usage is sent in a last chunk with
// no choices when opts.IncludeUsage is set.
func (Chat) NewStreamEncoder(w io.Writer, opts *loom.Options) loom.StreamEncoder {
	e := &encoder{w: w}
	if opts != nil {
		e.model, e.includeUsage = opts.Model, opts.IncludeUsage
	}
	return e
}

type encoder struct {
	w            io.Writer
	model        string
	includeUsage bool
	id           string
	created      int64
	tools        map[int]int // part index to tool call index
	usage        *loom.Usage
	started      bool
	stopped      bool
	closed       bool
	// bases maps a text part to the code points of content before it;
	// length counts the content sent.
	bases  map[int]int
	length int
}

func (e *encoder) chunk(delta Delta, finish *string) error {
	return wire.JSONFrame(e.w, "", &Chunk{
		ID: e.id, Object: "chat.completion.chunk", Created: e.created, Model: e.model,
		Choices: []ChunkChoice{{Delta: delta, FinishReason: finish}},
	})
}

func (e *encoder) start(id, model string, created int64) error {
	e.started = true
	e.id = chatID(id)
	e.created = createdAt(created)
	if e.model == "" {
		e.model = model
	}
	empty := ""
	return e.chunk(Delta{Role: "assistant", Content: &empty}, nil)
}

func createdAt(t int64) int64 { return created(t) }

func (e *encoder) Encode(ev loom.Event) error {
	if e.closed {
		return nil
	}
	if !e.started && ev.Kind != loom.EventStart && ev.Kind != loom.EventError {
		if err := e.start("", "", 0); err != nil {
			return err
		}
	}
	switch ev.Kind {
	case loom.EventStart:
		if e.started {
			return nil
		}
		return e.start(ev.ID, ev.Model, ev.Created)
	case loom.EventPartStart:
		if ev.Part == loom.PartText {
			if e.bases == nil {
				e.bases = map[int]int{}
			}
			e.bases[ev.Index] = e.length
		}
		if ev.Part != loom.PartToolCall {
			return nil
		}
		if e.tools == nil {
			e.tools = map[int]int{}
		}
		i := len(e.tools)
		e.tools[ev.Index] = i
		id := ev.ID
		if id == "" {
			id = wire.ID("call_", e.id, ev.Name, strconv.Itoa(i))
		}
		return e.chunk(Delta{ToolCalls: []ToolCall{{Index: &i, ID: id, Type: "function", Function: FunctionCall{Name: ev.Name}}}}, nil)
	case loom.EventText:
		if e.bases == nil {
			e.bases = map[int]int{}
		}
		if _, ok := e.bases[ev.Index]; !ok {
			e.bases[ev.Index] = e.length
		}
		e.length += wire.RuneLen(ev.Text)
		t := ev.Text
		return e.chunk(Delta{Content: &t}, nil)
	case loom.EventCitation:
		if ev.Citation == nil {
			return nil
		}
		base, ok := e.bases[ev.Index]
		if !ok {
			base = e.length
		}
		return e.chunk(Delta{Annotations: []Annotation{encodeAnnotation(*ev.Citation, base)}}, nil)
	case loom.EventThinking:
		return e.chunk(Delta{ReasoningContent: ev.Text}, nil)
	case loom.EventArgs:
		i, ok := e.tools[ev.Index]
		if !ok {
			return nil // no tool call was opened at this index
		}
		return e.chunk(Delta{ToolCalls: []ToolCall{{Index: &i, Function: FunctionCall{Arguments: ev.Text}}}}, nil)
	case loom.EventUsage:
		u := ev.Usage
		e.usage = &u
	case loom.EventStop:
		e.stopped = true
		f := encodeFinish(ev.Stop)
		return e.chunk(Delta{}, &f)
	case loom.EventError:
		// A caller-built event may lack its error.
		errv := cmp.Or(ev.Err, &loom.Error{Message: "stream failed"})
		e.closed = true
		b := errorBody(errv)
		return wire.JSONFrame(e.w, "", &ErrorResponse{Error: b})
	}
	return nil
}

func (e *encoder) Close() error {
	if e.closed {
		return nil
	}
	e.closed = true
	if !e.started {
		if err := e.start("", "", 0); err != nil {
			return err
		}
	}
	if !e.stopped {
		f := encodeFinish(loom.StopEnd)
		if err := e.chunk(Delta{}, &f); err != nil {
			return err
		}
	}
	if e.includeUsage && e.usage != nil {
		if err := wire.JSONFrame(e.w, "", &Chunk{
			ID: e.id, Object: "chat.completion.chunk", Created: e.created, Model: e.model,
			Choices: []ChunkChoice{}, Usage: encodeUsage(*e.usage),
		}); err != nil {
			return err
		}
	}
	return wire.Frame(e.w, "", []byte("[DONE]"))
}

// Pass reports whether a same-dialect stream forwards event e unchanged. It
// holds back the usage-only chunk that PrepareRequest asked for when the
// client did not.
func (Chat) Pass(e sse.Event, opts *loom.Options) bool {
	if opts != nil && opts.IncludeUsage {
		return true
	}
	return !usageOnly(e.Data)
}

// usageOnly reports whether data is a chunk whose top-level choices is an
// empty array: the usage chunk that stream_options.include_usage adds.
func usageOnly(data []byte) bool {
	if !bytes.Contains(data, []byte(`"choices"`)) {
		return false
	}
	dec := jsontext.NewDecoder(bytes.NewReader(data))
	if tok, err := dec.ReadToken(); err != nil || tok.Kind() != '{' {
		return false
	}
	for dec.PeekKind() == '"' {
		name, err := dec.ReadToken()
		if err != nil {
			return false
		}
		if name.String() != "choices" {
			if err := dec.SkipValue(); err != nil {
				return false
			}
			continue
		}
		if tok, err := dec.ReadToken(); err != nil || tok.Kind() != '[' {
			return false
		}
		return dec.PeekKind() == ']'
	}
	return false
}
