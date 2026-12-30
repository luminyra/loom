package anthropic

import (
	"cmp"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"io"
	"maps"
	"slices"
	"strconv"
	"strings"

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
	// uses holds the open server_tool_use blocks of web searches by index,
	// and queries their queries by ID.
	uses    map[int]*pendingSearch
	queries map[string]string
	// texts counts the code points of open text blocks; cites holds their
	// citations, sent when they stop.
	texts    map[int]int
	cites    map[int][]loom.Citation
	searches int64
	unseen   int
	// usage is that of the message, runs its iterations.
	usage loom.Usage
	runs  []Iteration
	stop  loom.StopReason
	seq   string
	raw   string
}

// Unseen implements loom.UnseenCounter.
func (d *decoder) Unseen() int { return d.unseen }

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
		d.usage, d.runs = messageUsage(m.Usage), m.Usage.Iterations
		if err := emit(loom.Event{Kind: loom.EventStart, ID: m.ID, Model: m.Model}); err != nil {
			return err
		}
		return emit(loom.Event{Kind: loom.EventUsage, Usage: withIterations(d.usage, d.runs)})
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
			if d.texts == nil {
				d.texts = map[int]int{}
			}
			d.texts[ev.Index] = wire.RuneLen(b.Text)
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
		case "server_tool_use", searchResult:
			if b.Type == searchResult || b.Name == searchTool {
				return d.search(ev.Index, b, emit)
			}
			start.Part, start.ID, start.Name = loom.PartToolCall, b.ID, b.Name
			if len(b.Input) > 0 && string(b.Input) != "{}" {
				initial = loom.Event{Kind: loom.EventArgs, Index: ev.Index, Text: string(b.Input)}
			}
		case "tool_use":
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
		if u := d.uses[ev.Index]; u != nil && ev.Delta != nil {
			if dl := ev.Delta; dl.PartialJSON != nil {
				u.input.WriteString(*dl.PartialJSON)
				d.unseen += len(*dl.PartialJSON)
			}
			return nil
		}
		if ev.Delta == nil {
			return nil
		}
		if d.skip[ev.Index] {
			d.unseen += len(ev.Delta.Text)
			if ev.Delta.PartialJSON != nil {
				d.unseen += len(*ev.Delta.PartialJSON)
			}
			return nil
		}
		dl := ev.Delta
		switch dl.Type {
		case "text_delta":
			if d.texts != nil {
				d.texts[ev.Index] += wire.RuneLen(dl.Text)
			}
			return emit(loom.Event{Kind: loom.EventText, Index: ev.Index, Text: dl.Text})
		case "citations_delta":
			if c := dl.Citation; c != nil && c.Type == searchLocation {
				if d.cites == nil {
					d.cites = map[int][]loom.Citation{}
				}
				d.cites[ev.Index] = append(d.cites[ev.Index], loom.Citation{URL: c.URL, Title: c.Title, Snippet: c.CitedText})
			}
			return nil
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
		if u := d.uses[ev.Index]; u != nil {
			delete(d.uses, ev.Index)
			if d.queries == nil {
				d.queries = map[string]string{}
			}
			d.queries[u.id] = searchQuery(jsontext.Value(u.input.String()))
			return nil
		}
		if d.skip[ev.Index] || !d.open[ev.Index] {
			return nil
		}
		if err := d.cite(ev.Index, emit); err != nil {
			return err
		}
		delete(d.open, ev.Index)
		return emit(loom.Event{Kind: loom.EventPartStop, Index: ev.Index})
	case "message_delta":
		if dl := ev.Delta; dl != nil && dl.StopReason != nil {
			d.stop, d.seq = decodeStop(dl.StopReason, dl.StopSequence)
			d.raw = *dl.StopReason
		}
		if u := ev.Usage; u != nil {
			next := messageUsage(*u)
			d.usage.Output = next.Output
			if next.WebSearches > 0 {
				d.usage.WebSearches = next.WebSearches
			}
			if u.ServerToolUse != nil {
				d.usage.OtherCalls = next.OtherCalls
			}
			if next.Input > 0 {
				d.usage.Input = next.Input
			}
			if next.CacheRead > 0 {
				d.usage.CacheRead = next.CacheRead
			}
			if next.ServiceTier != "" {
				d.usage.ServiceTier = next.ServiceTier
			}
			if u.Iterations != nil {
				d.runs = u.Iterations
			}
			d.cacheWrites(u, next)
			return emit(loom.Event{Kind: loom.EventUsage, Usage: withIterations(d.usage, d.runs)})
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

// cacheWrites updates the cache writes from a message_delta. Its usage
// repeats their total without the lifetimes that message_start told apart, so
// only what the total grew by is new.
func (d *decoder) cacheWrites(u *Usage, next loom.Usage) {
	total := next.CacheWrite5m + next.CacheWrite1h
	grown := total - d.usage.CacheWrite5m - d.usage.CacheWrite1h
	switch {
	case total == 0:
	case u.CacheCreation != nil || grown < 0:
		d.usage.CacheWrite5m, d.usage.CacheWrite1h = next.CacheWrite5m, next.CacheWrite1h
	case d.usage.CacheWrite1h > 0 && d.usage.CacheWrite5m == 0:
		d.usage.CacheWrite1h += grown
	default:
		d.usage.CacheWrite5m += grown
	}
}

// pendingSearch is the server_tool_use block of a web search.
type pendingSearch struct {
	id    string
	input strings.Builder
}

// search handles the two blocks of a web search: it keeps the query of
// the server_tool_use and sends the search whole with its result.
func (d *decoder) search(index int, b *Block, emit func(loom.Event) error) error {
	d.skip[index] = true
	if b.Type == "server_tool_use" {
		if d.uses == nil {
			d.uses = map[int]*pendingSearch{}
		}
		u := &pendingSearch{id: b.ID}
		if len(b.Input) > 0 && string(b.Input) != "{}" {
			u.input.Write(b.Input)
		}
		d.uses[index] = u
		d.searches++
		return nil
	}
	s := &loom.Search{ID: b.ToolUseID, Query: d.queries[b.ToolUseID]}
	fillSearch(s, b.Content)
	if err := emit(loom.Event{Kind: loom.EventPartStart, Index: index, Part: loom.PartWebSearch, Search: s}); err != nil {
		return err
	}
	return emit(loom.Event{Kind: loom.EventPartStop, Index: index})
}

// cite sends the citations of a text block as it stops, bound to the
// whole block.
func (d *decoder) cite(index int, emit func(loom.Event) error) error {
	cs := d.cites[index]
	delete(d.cites, index)
	n := d.texts[index]
	delete(d.texts, index)
	for _, c := range cs {
		c.End = n
		if err := emit(loom.Event{Kind: loom.EventCitation, Index: index, Citation: &c}); err != nil {
			return err
		}
	}
	return nil
}

func (d *decoder) finish(emit func(loom.Event) error) error {
	if d.stopped {
		return nil
	}
	if d.usage.WebSearches == 0 && d.searches > 0 {
		d.usage.WebSearches = d.searches
		if err := emit(loom.Event{Kind: loom.EventUsage, Usage: withIterations(d.usage, d.runs)}); err != nil {
			return err
		}
	}
	for _, i := range slices.Sorted(maps.Keys(d.open)) {
		if err := d.cite(i, emit); err != nil {
			return err
		}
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
	e := &encoder{w: w, opts: opts, open: -1, blocks: map[int]block{}}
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
	opts    *loom.Options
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
	// text is the text of the open text block.
	text strings.Builder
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

type citationsDelta struct {
	Type     string   `json:"type"`
	Citation Citation `json:"citation"`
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
		if ev.Part == loom.PartWebSearch {
			return e.search(ev.Search)
		}
		if ev.Part == loom.PartImage || ev.Part == loom.PartFile {
			return e.opts.Lose("assistant " + ev.Part.String())
		}
		return e.open1(ev.Index, ev.Part, ev)
	case loom.EventCitation:
		if b, ok := e.blocks[ev.Index]; ok && b.kind == loom.PartText && ev.Index == e.open && ev.Citation != nil {
			c := encodeCitation(*ev.Citation, spanText(e.text.String(), *ev.Citation))
			return wire.JSONFrame(e.w, "content_block_delta", &blockEvent{Type: "content_block_delta", Index: b.index, Delta: citationsDelta{"citations_delta", c}})
		}
	case loom.EventText:
		if err := e.delta(ev.Index, loom.PartText, textDelta{"text_delta", ev.Text}); err != nil {
			return err
		}
		e.text.WriteString(ev.Text)
		return nil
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
		// A caller-built event may lack its error.
		errv := cmp.Or(ev.Err, &loom.Error{Message: "stream failed"})
		e.closed = true
		if err := e.closeBlock(); err != nil {
			return err
		}
		return wire.JSONFrame(e.w, "error", &ErrorResponse{Type: "error", Error: ErrorBody{Type: errorTypes[errv.Kind], Message: errv.Message, Code: errv.Code}})
	}
	return nil
}

func (e *encoder) open1(index int, kind loom.PartKind, ev loom.Event) error {
	if err := e.closeBlock(); err != nil {
		return err
	}
	b := block{index: e.next, kind: kind}
	e.next++
	e.text.Reset()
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

// search writes a web search as a server_tool_use block, whose input
// streams the query, and its web_search_tool_result block.
func (e *encoder) search(s *loom.Search) error {
	if err := e.closeBlock(); err != nil {
		return err
	}
	if s == nil {
		s = &loom.Search{}
	}
	use, result := searchBlocks(s, e.next)
	input := string(use.Input)
	use.Input = jsontext.Value("{}")
	frames := []blockEvent{
		{Type: "content_block_start", Index: e.next, ContentBlock: use},
		{Type: "content_block_delta", Index: e.next, Delta: jsonDelta{"input_json_delta", input}},
		{Type: "content_block_stop", Index: e.next},
		{Type: "content_block_start", Index: e.next + 1, ContentBlock: result},
		{Type: "content_block_stop", Index: e.next + 1},
	}
	e.next += 2
	for i := range frames {
		if err := wire.JSONFrame(e.w, frames[i].Type, &frames[i]); err != nil {
			return err
		}
	}
	return nil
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
