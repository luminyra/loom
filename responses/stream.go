package responses

import (
	"cmp"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"io"
	"strconv"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/internal/wire"
	"github.com/luminyra/trans/sse"
)

// NewStreamDecoder returns a decoder of Responses stream events.
func (API) NewStreamDecoder() loom.StreamDecoder {
	return &decoder{parts: map[string]int{}, args: map[int]bool{}}
}

type decoder struct {
	cited   map[string]bool // text parts whose annotations arrived as events
	started bool
	stopped bool
	next    int
	parts   map[string]int // wire key to IR index of open parts
	args    map[int]bool   // tool parts that received argument deltas
	summary map[int]int    // last summary index per reasoning part
	// What the items of the stream were, for a last event whose response
	// leaves its output out.
	called, refused bool
	counted         loom.Usage
	// unseen counts output without an event; sent are the items whose input
	// came in deltas.
	unseen int
	sent   map[int]bool
}

// Unseen implements loom.UnseenCounter.
func (d *decoder) Unseen() int { return d.unseen }

// skip counts a delta that has no event.
func (d *decoder) skip(ev StreamEvent) {
	d.unseen += len(ev.Delta)
	if d.sent == nil {
		d.sent = map[int]bool{}
	}
	d.sent[ev.OutputIndex] = true
}

func key(kind string, output, content int) string {
	return kind + strconv.Itoa(output) + "/" + strconv.Itoa(content)
}

func (d *decoder) open(k string, ev loom.Event, emit func(loom.Event) error) error {
	if _, ok := d.parts[k]; ok {
		return nil
	}
	ev.Kind, ev.Index = loom.EventPartStart, d.next
	d.parts[k] = d.next
	d.next++
	return emit(ev)
}

func (d *decoder) closePart(k string, emit func(loom.Event) error) error {
	i, ok := d.parts[k]
	if !ok {
		return nil
	}
	delete(d.parts, k)
	return emit(loom.Event{Kind: loom.EventPartStop, Index: i})
}

func (d *decoder) Decode(e sse.Event, emit func(loom.Event) error) error {
	if len(e.Data) == 0 || string(e.Data) == "[DONE]" {
		return nil
	}
	var ev StreamEvent
	if err := json.Unmarshal(e.Data, &ev); err != nil {
		// The items came in events of their own, so what the last event
		// says about the whole response counts even when they cannot be read.
		last, ok := lastEvent(e.Data)
		if !ok {
			return loom.Malformed(err)
		}
		ev = last
	}
	switch ev.Type {
	case "response.created":
		if d.started || ev.Response == nil {
			return nil
		}
		d.started = true
		return emit(loom.Event{Kind: loom.EventStart, ID: ev.Response.ID, Model: ev.Response.Model, Created: ev.Response.CreatedAt})
	case "response.output_item.added":
		it := ev.Item
		if it == nil {
			return nil
		}
		switch it.Type {
		case "reasoning":
			return d.open(key("r", ev.OutputIndex, 0), loom.Event{Part: loom.PartThinking}, emit)
		case "function_call":
			return d.open(key("f", ev.OutputIndex, 0), loom.Event{Part: loom.PartToolCall, ID: it.CallID, Name: it.Name}, emit)
		}
	case "response.content_part.added":
		if ev.Part != nil && (ev.Part.Type == "output_text" || ev.Part.Type == "refusal") {
			d.refused = d.refused || ev.Part.Type == "refusal"
			return d.open(key("t", ev.OutputIndex, ev.ContentIndex), loom.Event{Part: loom.PartText}, emit)
		}
	case "response.output_text.delta", "response.refusal.delta":
		d.refused = d.refused || ev.Type == "response.refusal.delta"
		k := key("t", ev.OutputIndex, ev.ContentIndex)
		if err := d.open(k, loom.Event{Part: loom.PartText}, emit); err != nil {
			return err
		}
		return emit(loom.Event{Kind: loom.EventText, Index: d.parts[k], Text: ev.Delta})
	case "response.output_text.annotation.added":
		k := key("t", ev.OutputIndex, ev.ContentIndex)
		i, ok := d.parts[k]
		var a Annotation
		if !ok || json.Unmarshal(ev.Annotation, &a) != nil || a.Type != "url_citation" {
			return nil
		}
		if d.cited == nil {
			d.cited = map[string]bool{}
		}
		d.cited[k] = true
		c := decodeCitation(a)
		return emit(loom.Event{Kind: loom.EventCitation, Index: i, Citation: &c})
	case "response.content_part.done":
		k := key("t", ev.OutputIndex, ev.ContentIndex)
		if ev.Part != nil {
			if err := d.cite(k, ev.Part.Annotations, emit); err != nil {
				return err
			}
		}
		return d.closePart(k, emit)
	case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
		k := key("r", ev.OutputIndex, 0)
		if err := d.open(k, loom.Event{Part: loom.PartThinking}, emit); err != nil {
			return err
		}
		i := d.parts[k]
		text := ev.Delta
		if d.summary == nil {
			d.summary = map[int]int{}
		}
		if last, ok := d.summary[i]; ok && last != ev.SummaryIndex {
			text = "\n\n" + text
		}
		d.summary[i] = ev.SummaryIndex
		return emit(loom.Event{Kind: loom.EventThinking, Index: i, Text: text})
	case "response.function_call_arguments.delta":
		k := key("f", ev.OutputIndex, 0)
		i, ok := d.parts[k]
		if !ok || ev.Delta == "" {
			d.skip(ev)
			return nil
		}
		d.args[i] = true
		return emit(loom.Event{Kind: loom.EventArgs, Index: i, Text: ev.Delta})
	case "response.output_item.done":
		it := ev.Item
		if it == nil {
			return nil
		}
		countCall(&d.counted, it.Type)
		switch it.Type {
		case "custom_tool_call":
			if it.Input != nil && !d.sent[ev.OutputIndex] {
				d.unseen += len(*it.Input)
			}
		case "reasoning":
			k := key("r", ev.OutputIndex, 0)
			if it.EncryptedContent == "" {
				if _, ok := d.parts[k]; !ok && len(it.Summary) == 0 {
					return nil
				}
			}
			if err := d.open(k, loom.Event{Part: loom.PartThinking}, emit); err != nil {
				return err
			}
			if it.EncryptedContent != "" {
				sig := loom.ParseSignature(name, it.EncryptedContent)
				if sig.Origin == name {
					sig.Value = joinSig(it.ID, it.EncryptedContent)
				}
				if err := emit(loom.Event{Kind: loom.EventSignature, Index: d.parts[k], Signature: sig}); err != nil {
					return err
				}
			}
			return d.closePart(k, emit)
		case "function_call":
			k := key("f", ev.OutputIndex, 0)
			if err := d.open(k, loom.Event{Part: loom.PartToolCall, ID: it.CallID, Name: it.Name}, emit); err != nil {
				return err
			}
			d.called = true
			i := d.parts[k]
			if !d.args[i] && it.Arguments != nil && *it.Arguments != "" {
				if err := emit(loom.Event{Kind: loom.EventArgs, Index: i, Text: *it.Arguments}); err != nil {
					return err
				}
			}
			return d.closePart(k, emit)
		case "message":
			for c := range len(it.Content.Parts) + 1 {
				k := key("t", ev.OutputIndex, c)
				if c < len(it.Content.Parts) {
					if err := d.cite(k, it.Content.Parts[c].Annotations, emit); err != nil {
						return err
					}
				}
				if err := d.closePart(k, emit); err != nil {
					return err
				}
			}
		case "web_search_call":
			i := d.next
			d.next++
			if err := emit(loom.Event{Kind: loom.EventPartStart, Index: i, Part: loom.PartWebSearch, Search: decodeSearch(*it)}); err != nil {
				return err
			}
			return emit(loom.Event{Kind: loom.EventPartStop, Index: i})
		}
	case "response.completed", "response.incomplete":
		if ev.Response == nil || d.stopped {
			return nil
		}
		if err := d.closeAll(emit); err != nil {
			return err
		}
		d.stopped = true
		r := decodeResponse(ev.Response)
		r.Usage.WebSearches = max(r.Usage.WebSearches, d.counted.WebSearches)
		r.Usage.OtherCalls = max(r.Usage.OtherCalls, d.counted.OtherCalls)
		if r.Stop == loom.StopEnd && d.called {
			r.Stop = loom.StopToolUse
		} else if r.Stop == loom.StopEnd && d.refused {
			r.Stop = loom.StopRefusal
		}
		if err := emit(loom.Event{Kind: loom.EventUsage, Usage: r.Usage}); err != nil {
			return err
		}
		return emit(loom.Event{Kind: loom.EventStop, Stop: r.Stop, RawStop: r.RawStop})
	case "response.failed":
		msg, code := "response failed", ""
		if ev.Response != nil && ev.Response.Error != nil {
			msg, code = ev.Response.Error.Message, ev.Response.Error.Code
		}
		if ev.Response != nil && ev.Response.Usage != nil {
			u := decodeUsage(ev.Response.Usage, ev.Response.ServiceTier)
			u.WebSearches, u.OtherCalls = d.counted.WebSearches, d.counted.OtherCalls
			if err := emit(loom.Event{Kind: loom.EventUsage, Usage: u}); err != nil {
				return err
			}
		}
		d.stopped = true
		return emit(loom.Event{Kind: loom.EventError, Err: &loom.Error{Kind: errorKind(code), Message: msg, Type: code}})
	case "error":
		d.stopped = true
		if ev.Message == "" && ev.Code == "" {
			// The API also nests the error, as its error bodies do.
			return emit(loom.Event{Kind: loom.EventError, Err: decodeError(e.Data)})
		}
		return emit(loom.Event{Kind: loom.EventError, Err: &loom.Error{Kind: errorKind(ev.Code), Message: ev.Message, Type: ev.Code}})
	default:
		if strings.HasSuffix(ev.Type, ".delta") {
			d.skip(ev)
		}
	}
	return nil
}

// lastEvent reads the last event of a stream without the output of its
// response.
func lastEvent(data []byte) (StreamEvent, bool) {
	var ev struct {
		Type     string `json:"type"`
		Response *struct {
			ID                string             `json:"id"`
			Model             string             `json:"model"`
			Status            string             `json:"status"`
			Usage             *Usage             `json:"usage"`
			IncompleteDetails *IncompleteDetails `json:"incomplete_details"`
			ServiceTier       string             `json:"service_tier"`
		} `json:"response"`
	}
	if json.Unmarshal(data, &ev) != nil || ev.Response == nil {
		return StreamEvent{}, false
	}
	switch ev.Type {
	case "response.completed", "response.incomplete", "response.failed":
	default:
		return StreamEvent{}, false
	}
	r := ev.Response
	return StreamEvent{Type: ev.Type, Response: &Response{ID: r.ID, Model: r.Model, Status: r.Status, Usage: r.Usage, IncompleteDetails: r.IncompleteDetails, ServiceTier: r.ServiceTier}}, true
}

// cite emits the url_citation annotations of an open text part that its
// stream did not announce one by one.
func (d *decoder) cite(k string, annotations []jsontext.Value, emit func(loom.Event) error) error {
	i, ok := d.parts[k]
	if !ok || d.cited[k] {
		return nil
	}
	for _, c := range decodeCitations(annotations) {
		if err := emit(loom.Event{Kind: loom.EventCitation, Index: i, Citation: &c}); err != nil {
			return err
		}
	}
	return nil
}

func errorKind(code string) loom.ErrorKind {
	switch code {
	case "rate_limit_exceeded", "insufficient_quota":
		return loom.ErrorRateLimit
	case "server_is_overloaded", "slow_down":
		return loom.ErrorOverloaded
	case "invalid_prompt", "invalid_request_error", "context_length_exceeded":
		return loom.ErrorInvalidRequest
	}
	return loom.ErrorServer
}

func (d *decoder) closeAll(emit func(loom.Event) error) error {
	for d.next > 0 && len(d.parts) > 0 {
		// Close in index order.
		lowest, lk := -1, ""
		for k, i := range d.parts {
			if lowest < 0 || i < lowest {
				lowest, lk = i, k
			}
		}
		if err := d.closePart(lk, emit); err != nil {
			return err
		}
	}
	return nil
}

func (d *decoder) Close(func(loom.Event) error) error {
	if !d.stopped {
		return loom.ErrTruncated
	}
	return nil
}

// NewStreamEncoder returns an encoder of Responses stream events, with the
// event sequence numbers and the full response in the last event.
func (API) NewStreamEncoder(w io.Writer, opts *loom.Options) loom.StreamEncoder {
	e := &encoder{w: w, opts: opts}
	if opts != nil {
		e.model = opts.Model
	}
	return e
}

type encoder struct {
	w       io.Writer
	opts    *loom.Options
	model   string
	id      string
	created int64
	seq     int
	started bool
	closed  bool
	output  []Item
	cur     *current
	usage   loom.Usage
	stop    loom.StopReason
	// texts maps the IR index of a finished text part to its output index.
	texts map[int]int
}

// current is the output item being streamed.
type current struct {
	index       int // IR part index
	kind        loom.PartKind
	out         int // output index
	item        Item
	text        strings.Builder
	sig         loom.Signature
	search      *loom.Search
	media       *loom.Media
	annotations []jsontext.Value
}

type frame struct {
	Type            string         `json:"type"`
	SequenceNumber  int            `json:"sequence_number"`
	Response        *Response      `json:"response,omitzero"`
	OutputIndex     *int           `json:"output_index,omitzero"`
	ItemID          string         `json:"item_id,omitzero"`
	ContentIndex    *int           `json:"content_index,omitzero"`
	SummaryIndex    *int           `json:"summary_index,omitzero"`
	Item            *Item          `json:"item,omitzero"`
	Part            *Part          `json:"part,omitzero"`
	Delta           *string        `json:"delta,omitzero"`
	Text            *string        `json:"text,omitzero"`
	Arguments       *string        `json:"arguments,omitzero"`
	Logprobs        []any          `json:"logprobs,omitzero"`
	AnnotationIndex *int           `json:"annotation_index,omitzero"`
	Annotation      jsontext.Value `json:"annotation,omitzero"`
}

var zero = 0

func (e *encoder) emit(f frame) error {
	f.SequenceNumber = e.seq
	e.seq++
	return wire.JSONFrame(e.w, f.Type, &f)
}

func (e *encoder) response(status string) *Response {
	return &Response{ID: e.id, Object: "response", CreatedAt: e.created, Status: status, Model: e.model, Output: []Item{}}
}

func (e *encoder) start(id, model string, created int64) error {
	e.started = true
	e.id, e.created = responseID(id), createdAt(created)
	if e.model == "" {
		e.model = model
	}
	if err := e.emit(frame{Type: "response.created", Response: e.response("in_progress")}); err != nil {
		return err
	}
	return e.emit(frame{Type: "response.in_progress", Response: e.response("in_progress")})
}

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
		if ev.Part == loom.PartFile || (ev.Part == loom.PartImage && !isImage(ev.Part, ev.Media)) {
			return e.opts.Lose("assistant " + ev.Part.String())
		}
		return e.open(ev.Index, ev.Part, ev)
	case loom.EventText:
		if err := e.ensure(ev.Index, loom.PartText); err != nil {
			return err
		}
		e.cur.text.WriteString(ev.Text)
		d := ev.Text
		return e.emit(frame{Type: "response.output_text.delta", ItemID: e.cur.item.ID, OutputIndex: &e.cur.out, ContentIndex: &zero, Delta: &d, Logprobs: []any{}})
	case loom.EventThinking:
		if err := e.ensure(ev.Index, loom.PartThinking); err != nil {
			return err
		}
		e.cur.text.WriteString(ev.Text)
		d := ev.Text
		return e.emit(frame{Type: "response.reasoning_summary_text.delta", ItemID: e.cur.item.ID, OutputIndex: &e.cur.out, SummaryIndex: &zero, Delta: &d})
	case loom.EventSignature:
		if e.cur != nil && e.cur.index == ev.Index && e.cur.kind == loom.PartThinking {
			e.cur.sig = ev.Signature
		}
	case loom.EventArgs:
		if err := e.ensure(ev.Index, loom.PartToolCall); err != nil {
			return err
		}
		e.cur.text.WriteString(ev.Text)
		d := ev.Text
		return e.emit(frame{Type: "response.function_call_arguments.delta", ItemID: e.cur.item.ID, OutputIndex: &e.cur.out, Delta: &d})
	case loom.EventPartStop:
		if e.cur != nil && e.cur.index == ev.Index {
			return e.finish()
		}
	case loom.EventCitation:
		return e.cite(ev)
	case loom.EventUsage:
		e.usage = ev.Usage
	case loom.EventStop:
		e.stop = ev.Stop
	case loom.EventError:
		// A caller-built event may lack its error.
		errv := cmp.Or(ev.Err, &loom.Error{Message: "stream failed"})
		if err := e.finish(); err != nil {
			return err
		}
		r := e.response("failed")
		r.Output = e.output
		r.Error = &ErrorBody{Code: errorCode(errv.Kind), Message: errv.Message}
		e.closed = true
		return e.emit(frame{Type: "response.failed", Response: r})
	}
	return nil
}

// cite adds a citation to a text part, the open one or one finished, and
// announces it.
func (e *encoder) cite(ev loom.Event) error {
	if ev.Citation == nil {
		return nil
	}
	a := encodeCitation(*ev.Citation)
	var id string
	var out, n int
	if c := e.cur; c != nil && c.index == ev.Index && c.kind == loom.PartText {
		n = len(c.annotations)
		c.annotations = append(c.annotations, a)
		id, out = c.item.ID, c.out
	} else if o, ok := e.texts[ev.Index]; ok {
		it := &e.output[o]
		parts := it.Content.Parts
		n = len(parts[0].Annotations)
		parts[0].Annotations = append(parts[0].Annotations, a)
		id, out = it.ID, o
	} else {
		return nil
	}
	return e.emit(frame{Type: "response.output_text.annotation.added", ItemID: id, OutputIndex: &out, ContentIndex: &zero, AnnotationIndex: &n, Annotation: a})
}

func errorCode(k loom.ErrorKind) string {
	switch k {
	case loom.ErrorRateLimit:
		return "rate_limit_exceeded"
	case loom.ErrorOverloaded:
		return "server_is_overloaded"
	case loom.ErrorInvalidRequest:
		return "invalid_prompt"
	}
	return "server_error"
}

func (e *encoder) ensure(index int, kind loom.PartKind) error {
	if e.cur != nil && e.cur.index == index {
		return nil
	}
	return e.open(index, kind, loom.Event{})
}

func (e *encoder) open(index int, kind loom.PartKind, ev loom.Event) error {
	if err := e.finish(); err != nil {
		return err
	}
	c := &current{index: index, kind: kind, out: len(e.output)}
	e.cur = c
	switch kind {
	case loom.PartThinking, loom.PartRedactedThinking:
		c.item = Item{Type: "reasoning", ID: itemID("rs_", e.id, c.out), Summary: []Part{}}
		c.sig = ev.Signature
		if err := e.emit(frame{Type: "response.output_item.added", OutputIndex: &c.out, Item: &c.item}); err != nil {
			return err
		}
		if kind == loom.PartRedactedThinking {
			return nil
		}
		empty := ""
		return e.emit(frame{Type: "response.reasoning_summary_part.added", ItemID: c.item.ID, OutputIndex: &c.out, SummaryIndex: &zero, Part: &Part{Type: "summary_text", Text: &empty}})
	case loom.PartToolCall:
		callID := ev.ID
		if callID == "" {
			callID = itemID("call_", e.id, c.out)
		}
		c.item = callItem(itemID("fc_", e.id, c.out), "in_progress", callID, ev.Name, "")
		return e.emit(frame{Type: "response.output_item.added", OutputIndex: &c.out, Item: &c.item})
	case loom.PartWebSearch:
		c.search = ev.Search
		c.item = searchItem(itemID("ws_", e.id, c.out), "in_progress", ev.Search)
		if err := e.emit(frame{Type: "response.output_item.added", OutputIndex: &c.out, Item: &c.item}); err != nil {
			return err
		}
		return e.emit(frame{Type: "response.web_search_call.in_progress", ItemID: c.item.ID, OutputIndex: &c.out})
	case loom.PartImage:
		c.media = ev.Media
		c.item = imageItem(itemID("ig_", e.id, c.out), "in_progress", ev.Media)
		if err := e.emit(frame{Type: "response.output_item.added", OutputIndex: &c.out, Item: &c.item}); err != nil {
			return err
		}
		return e.emit(frame{Type: "response.image_generation_call.in_progress", ItemID: c.item.ID, OutputIndex: &c.out})
	default:
		c.kind = loom.PartText
		c.item = messageItem(itemID("msg_", e.id, c.out), "in_progress", nil)
		if err := e.emit(frame{Type: "response.output_item.added", OutputIndex: &c.out, Item: &c.item}); err != nil {
			return err
		}
		empty := ""
		return e.emit(frame{Type: "response.content_part.added", ItemID: c.item.ID, OutputIndex: &c.out, ContentIndex: &zero, Part: &Part{Type: "output_text", Text: &empty, Annotations: []jsontext.Value{}}})
	}
}

// finish completes the current item.
func (e *encoder) finish() error {
	c := e.cur
	if c == nil {
		return nil
	}
	e.cur = nil
	text := c.text.String()
	var done Item
	switch c.kind {
	case loom.PartThinking, loom.PartRedactedThinking:
		done = reasoningItem(c.item.ID, text, c.sig)
		if c.kind == loom.PartThinking {
			part := Part{Type: "summary_text", Text: &text}
			if err := e.emit(frame{Type: "response.reasoning_summary_text.done", ItemID: c.item.ID, OutputIndex: &c.out, SummaryIndex: &zero, Text: &text}); err != nil {
				return err
			}
			if err := e.emit(frame{Type: "response.reasoning_summary_part.done", ItemID: c.item.ID, OutputIndex: &c.out, SummaryIndex: &zero, Part: &part}); err != nil {
				return err
			}
		}
		done.ID = c.item.ID
	case loom.PartToolCall:
		done = callItem(c.item.ID, "completed", c.item.CallID, c.item.Name, string(wire.Args(jsontext.Value(text))))
		if err := e.emit(frame{Type: "response.function_call_arguments.done", ItemID: c.item.ID, OutputIndex: &c.out, Arguments: done.Arguments}); err != nil {
			return err
		}
	case loom.PartWebSearch:
		if err := e.emit(frame{Type: "response.web_search_call.completed", ItemID: c.item.ID, OutputIndex: &c.out}); err != nil {
			return err
		}
		done = searchItem(c.item.ID, "completed", c.search)
	case loom.PartImage:
		if err := e.emit(frame{Type: "response.image_generation_call.completed", ItemID: c.item.ID, OutputIndex: &c.out}); err != nil {
			return err
		}
		done = imageItem(c.item.ID, "completed", c.media)
	default:
		annotations := c.annotations
		if annotations == nil {
			annotations = []jsontext.Value{}
		}
		part := Part{Type: "output_text", Text: &text, Annotations: annotations}
		if e.texts == nil {
			e.texts = map[int]int{}
		}
		e.texts[c.index] = c.out
		if err := e.emit(frame{Type: "response.output_text.done", ItemID: c.item.ID, OutputIndex: &c.out, ContentIndex: &zero, Text: &text, Logprobs: []any{}}); err != nil {
			return err
		}
		if err := e.emit(frame{Type: "response.content_part.done", ItemID: c.item.ID, OutputIndex: &c.out, ContentIndex: &zero, Part: &part}); err != nil {
			return err
		}
		done = messageItem(c.item.ID, "completed", []Part{part})
	}
	e.output = append(e.output, done)
	return e.emit(frame{Type: "response.output_item.done", OutputIndex: &c.out, Item: &done})
}

func (e *encoder) Close() error {
	if e.closed {
		return nil
	}
	if !e.started {
		if err := e.start("", "", 0); err != nil {
			return err
		}
	}
	if err := e.finish(); err != nil {
		return err
	}
	e.closed = true
	status, details := statusOf(e.stop)
	r := e.response(status)
	r.Output = e.output
	r.IncompleteDetails = details
	r.Usage = encodeUsage(e.usage)
	typ := "response.completed"
	if status == "incomplete" {
		typ = "response.incomplete"
	}
	return e.emit(frame{Type: typ, Response: r})
}
