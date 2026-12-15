package anthropic

import (
	"encoding/json/jsontext"
	"encoding/json/v2"
	"io"
	"maps"
	"slices"
	"strconv"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/wire"
	"github.com/luminyra/trans/sse"
)

// NewStreamDecoder returns a decoder of Messages stream events.
func (Messages) NewStreamDecoder() loom.StreamDecoder {
	return &decoder{skip: map[int]bool{}}
}

type decoder struct {
	started bool
	stopped bool
	open    map[int]bool
	skip    map[int]bool
	usage   loom.Usage
	stop    loom.StopReason
	seq     string
	raw     string
}

func (d *decoder) Decode(e sse.Event, emit func(loom.Event) error) error {
	if len(e.Data) == 0 {
		return nil
	}
	var ev StreamEvent
	if err := json.Unmarshal(e.Data, &ev); err != nil {
		return loom.Malformed(err)
	}
	switch ev.Type {
	case "message_start":
		d.started = true
		m := ev.Message
		if m == nil {
			m = &Response{}
		}
		d.usage = decodeUsage(m.Usage)
		if err := emit(loom.Event{Kind: loom.EventStart, ID: m.ID, Model: m.Model}); err != nil {
			return err
		}
		return emit(loom.Event{Kind: loom.EventUsage, Usage: d.usage})
	case "content_block_start":
		b := ev.ContentBlock
		if b == nil {
			return nil
		}
		start := loom.Event{Kind: loom.EventPartStart, Index: ev.Index}
		var initial loom.Event
		switch b.Type {
		case "text":
			start.Part = loom.PartText
			if b.Text != "" {
				initial = loom.Event{Kind: loom.EventText, Index: ev.Index, Text: b.Text}
			}
		case "thinking":
			start.Part = loom.PartThinking
			if b.Thinking != nil && *b.Thinking != "" {
				initial = loom.Event{Kind: loom.EventThinking, Index: ev.Index, Text: *b.Thinking}
			}
		case "redacted_thinking":
			start.Part = loom.PartRedactedThinking
			start.Signature = loom.ParseSignature(name, b.Data)
		case "tool_use", "server_tool_use":
			start.Part, start.ID, start.Name = loom.PartToolCall, b.ID, b.Name
			if len(b.Input) > 0 && string(b.Input) != "{}" {
				initial = loom.Event{Kind: loom.EventArgs, Index: ev.Index, Text: string(b.Input)}
			}
		default:
			d.skip[ev.Index] = true
			return nil
		}
		if d.open == nil {
			d.open = map[int]bool{}
		}
		d.open[ev.Index] = true
		if err := emit(start); err != nil {
			return err
		}
		if initial.Kind != 0 {
			return emit(initial)
		}
	case "content_block_delta":
		if d.skip[ev.Index] || ev.Delta == nil {
			return nil
		}
		dl := ev.Delta
		switch dl.Type {
		case "text_delta":
			return emit(loom.Event{Kind: loom.EventText, Index: ev.Index, Text: dl.Text})
		case "thinking_delta":
			return emit(loom.Event{Kind: loom.EventThinking, Index: ev.Index, Text: dl.Thinking})
		case "signature_delta":
			return emit(loom.Event{Kind: loom.EventSignature, Index: ev.Index, Signature: loom.ParseSignature(name, dl.Signature)})
		case "input_json_delta":
			if dl.PartialJSON != nil && *dl.PartialJSON != "" {
				return emit(loom.Event{Kind: loom.EventArgs, Index: ev.Index, Text: *dl.PartialJSON})
			}
		}
	case "content_block_stop":
		if d.skip[ev.Index] || !d.open[ev.Index] {
			return nil
		}
		delete(d.open, ev.Index)
		return emit(loom.Event{Kind: loom.EventPartStop, Index: ev.Index})
	case "message_delta":
		if dl := ev.Delta; dl != nil && dl.StopReason != nil {
			d.stop, d.seq = decodeStop(dl.StopReason, dl.StopSequence)
			d.raw = *dl.StopReason
		}
		if u := ev.Usage; u != nil {
			next := decodeUsage(*u)
			d.usage.Output = next.Output
			if next.Input > 0 {
				d.usage.Input = next.Input
			}
			if next.CacheRead > 0 {
				d.usage.CacheRead = next.CacheRead
			}
			if next.CacheWrite5m+next.CacheWrite1h > 0 {
				d.usage.CacheWrite5m, d.usage.CacheWrite1h = next.CacheWrite5m, next.CacheWrite1h
			}
			return emit(loom.Event{Kind: loom.EventUsage, Usage: d.usage})
		}
	case "message_stop":
		return d.finish(emit)
	case "error":
		if ev.Error == nil {
			return nil
		}
		k, ok := errorKinds[ev.Error.Type]
		if !ok {
			k = loom.ErrorServer
		}
		d.stopped = true
		return emit(loom.Event{Kind: loom.EventError, Err: &loom.Error{Kind: k, Message: ev.Error.Message, Type: ev.Error.Type}})
	}
	return nil
}

func (d *decoder) finish(emit func(loom.Event) error) error {
	if d.stopped {
		return nil
	}
	for _, i := range slices.Sorted(maps.Keys(d.open)) {
		if err := emit(loom.Event{Kind: loom.EventPartStop, Index: i}); err != nil {
			return err
		}
	}
	clear(d.open)
	d.stopped = true
	stop := d.stop
	if stop == 0 {
		stop = loom.StopEnd
	}
	return emit(loom.Event{Kind: loom.EventStop, Stop: stop, StopSequence: d.seq, RawStop: d.raw})
}

func (d *decoder) Close(func(loom.Event) error) error {
	if !d.stopped {
		return loom.ErrTruncated
	}
	return nil
}

// NewStreamEncoder returns an encoder of Messages stream events.
func (Messages) NewStreamEncoder(w io.Writer, opts *loom.Options) loom.StreamEncoder {
	e := &encoder{w: w, open: -1, blocks: map[int]block{}}
	if opts != nil {
		e.model = opts.Model
	}
	return e
}

type block struct {
	index int
	kind  loom.PartKind
}

type encoder struct {
	w       io.Writer
	model   string
	id      string
	started bool
	closed  bool
	open    int // IR index of the open block, or -1
	next    int
	blocks  map[int]block
	usage   loom.Usage
	stop    loom.StopReason
	seq     string
}

type startEvent struct {
	Type    string   `json:"type"`
	Message Response `json:"message"`
}

type blockEvent struct {
	Type         string `json:"type"`
	Index        int    `json:"index"`
	ContentBlock any    `json:"content_block,omitzero"`
	Delta        any    `json:"delta,omitzero"`
}

type textDelta struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type thinkingDelta struct {
	Type     string `json:"type"`
	Thinking string `json:"thinking"`
}

type signatureDelta struct {
	Type      string `json:"type"`
	Signature string `json:"signature"`
}

type jsonDelta struct {
	Type        string `json:"type"`
	PartialJSON string `json:"partial_json"`
}

type thinkingBlock struct {
	Type      string `json:"type"`
	Thinking  string `json:"thinking"`
	Signature string `json:"signature"`
}

type redactedBlock struct {
	Type string `json:"type"`
	Data string `json:"data"`
}

type messageDelta struct {
	Type  string `json:"type"`
	Delta struct {
		StopReason   string  `json:"stop_reason"`
		StopSequence *string `json:"stop_sequence"`
	} `json:"delta"`
	Usage Usage `json:"usage"`
}

func (e *encoder) start(id, model string) error {
	e.started = true
	if e.model == "" {
		e.model = model
	}
	return wire.JSONFrame(e.w, "message_start", &startEvent{Type: "message_start", Message: Response{
		ID: messageID(id), Type: "message", Role: "assistant", Model: e.model, Content: []Block{}, Usage: encodeUsage(e.usage),
	}})
}

// Encode writes the frames for ev. message_start waits for the first event
// after Start other than usage, so that it carries the input usage when the
// upstream reports it early.
func (e *encoder) Encode(ev loom.Event) error {
	if e.closed {
		return nil
	}
	if ev.Kind == loom.EventStart {
		if !e.started && e.id == "" {
			e.id = messageID(ev.ID)
			if e.model == "" {
				e.model = ev.Model
			}
		}
		return nil
	}
	if ev.Kind == loom.EventUsage {
		e.usage = ev.Usage
		return nil
	}
	if !e.started && ev.Kind != loom.EventError {
		if err := e.start(e.id, ""); err != nil {
			return err
		}
	}
	switch ev.Kind {
	case loom.EventPartStart:
		return e.open1(ev.Index, ev.Part, ev)
	case loom.EventText:
		return e.delta(ev.Index, loom.PartText, textDelta{"text_delta", ev.Text})
	case loom.EventThinking:
		return e.delta(ev.Index, loom.PartThinking, thinkingDelta{"thinking_delta", ev.Text})
	case loom.EventSignature:
		if b, ok := e.blocks[ev.Index]; ok && b.kind == loom.PartThinking && ev.Index == e.open {
			return e.delta(ev.Index, loom.PartThinking, signatureDelta{"signature_delta", ev.Signature.Wrap(name)})
		}
	case loom.EventArgs:
		return e.delta(ev.Index, loom.PartToolCall, jsonDelta{"input_json_delta", ev.Text})
	case loom.EventPartStop:
		if ev.Index == e.open {
			return e.closeBlock()
		}
	case loom.EventStop:
		e.stop, e.seq = ev.Stop, ev.StopSequence
	case loom.EventError:
		e.closed = true
		if err := e.closeBlock(); err != nil {
			return err
		}
		return wire.JSONFrame(e.w, "error", &ErrorResponse{Type: "error", Error: ErrorBody{Type: errorTypes[ev.Err.Kind], Message: ev.Err.Message}})
	}
	return nil
}

func (e *encoder) open1(index int, kind loom.PartKind, ev loom.Event) error {
	if err := e.closeBlock(); err != nil {
		return err
	}
	b := block{index: e.next, kind: kind}
	e.next++
	e.blocks[index] = b
	e.open = index
	var cb any
	switch kind {
	case loom.PartThinking:
		cb = thinkingBlock{Type: "thinking"}
	case loom.PartRedactedThinking:
		cb = redactedBlock{"redacted_thinking", ev.Signature.Wrap(name)}
	case loom.PartToolCall:
		id := ev.ID
		if id == "" {
			id = wire.ID("toolu_", ev.Name, strconv.Itoa(b.index))
		}
		cb = Block{Type: "tool_use", ID: toolID(id), Name: ev.Name, Input: jsontext.Value("{}")}
	default:
		b.kind = loom.PartText
		e.blocks[index] = b
		cb = textDelta{Type: "text"}
	}
	return wire.JSONFrame(e.w, "content_block_start", &blockEvent{Type: "content_block_start", Index: b.index, ContentBlock: cb})
}

func (e *encoder) delta(index int, kind loom.PartKind, delta any) error {
	if index != e.open {
		if err := e.open1(index, kind, loom.Event{}); err != nil {
			return err
		}
	}
	return wire.JSONFrame(e.w, "content_block_delta", &blockEvent{Type: "content_block_delta", Index: e.blocks[index].index, Delta: delta})
}

func (e *encoder) closeBlock() error {
	if e.open < 0 {
		return nil
	}
	b := e.blocks[e.open]
	e.open = -1
	return wire.JSONFrame(e.w, "content_block_stop", &blockEvent{Type: "content_block_stop", Index: b.index})
}

func (e *encoder) Close() error {
	if e.closed {
		return nil
	}
	e.closed = true
	if !e.started {
		if err := e.start(e.id, ""); err != nil {
			return err
		}
	}
	if err := e.closeBlock(); err != nil {
		return err
	}
	md := messageDelta{Type: "message_delta", Usage: encodeUsage(e.usage)}
	md.Delta.StopReason = encodeStop(e.stop)
	if e.seq != "" {
		md.Delta.StopSequence = &e.seq
	}
	if err := wire.JSONFrame(e.w, "message_delta", &md); err != nil {
		return err
	}
	return wire.Frame(e.w, "message_stop", []byte(`{"type":"message_stop"}`))
}
