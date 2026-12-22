package openai

import (
	"bytes"
	"encoding/json/jsontext"

	"github.com/luminyra/loom"
)

// calls puts the tool calls of a stream in order. Each call becomes one
// part, and parts do not overlap, so the deltas of a call that starts
// before the one ahead of it has complete arguments are held until it does.
type calls struct {
	list []*call
	head int // the first call of list that is not closed
}

type call struct {
	wire     int // the call's index on the wire
	id, name string
	args     []byte
	sent     int // how much of args was sent
	part     int // the part's index, once open
	open     bool
	closed   bool
	done     bool // a later call took its place on the wire
}

// complete reports whether the call has all its arguments: a whole JSON
// object.
func (c *call) complete() bool {
	args := bytes.TrimRight(c.args, " \t\r\n")
	return c.done || c.closed || (bytes.HasSuffix(args, []byte("}")) && jsontext.Value(args).IsValid())
}

// add records a delta, starting a call when it belongs to none so far. A
// delta without an index belongs to the call it names, or to the last one.
// Some providers send every call at one index, so a new ID with a name
// starts a call there; some send a new ID with every delta of a call, but
// then without the name.
func (cs *calls) add(tc ToolCall) {
	var c *call
	for i := len(cs.list) - 1; i >= 0 && c == nil; i-- {
		if l := cs.list[i]; tc.Index != nil && l.wire == *tc.Index || tc.Index == nil && (tc.ID == "" || tc.ID == l.id) {
			c = l
		}
	}
	if c != nil {
		renamed := tc.ID != "" && c.id != "" && tc.ID != c.id && tc.Function.Name != ""
		again := (tc.Index == nil || c.closed) && tc.ID == "" && tc.Function.Name != "" && c.complete()
		if renamed || again {
			c.done = true
			c = nil
		}
	}
	if c == nil {
		c = &call{id: tc.ID, name: tc.Function.Name}
		if tc.Index != nil {
			c.wire = *tc.Index
		} else if n := len(cs.list); n > 0 {
			c.wire = cs.list[n-1].wire + 1
		}
		cs.list = append(cs.list, c)
	} else if !c.open {
		if c.id == "" {
			c.id = tc.ID
		}
		if c.name == "" {
			c.name = tc.Function.Name
		}
	}
	if !c.closed {
		c.args = append(c.args, tc.Function.Arguments...)
	}
}

// send emits what can go out in order: the head call as it comes, and the
// next once the head is complete. With all set it closes every call.
func (cs *calls) send(next *int, all bool, emit func(loom.Event) error) error {
	for cs.head < len(cs.list) {
		c := cs.list[cs.head]
		if !c.open {
			c.open, c.part = true, *next
			*next++
			if err := emit(loom.Event{Kind: loom.EventPartStart, Index: c.part, Part: loom.PartToolCall, ID: c.id, Name: c.name}); err != nil {
				return err
			}
		}
		if c.sent < len(c.args) {
			text := string(c.args[c.sent:])
			c.sent = len(c.args)
			if err := emit(loom.Event{Kind: loom.EventArgs, Index: c.part, Text: text}); err != nil {
				return err
			}
		}
		if !all && (cs.head == len(cs.list)-1 || !c.complete()) {
			return nil
		}
		cs.head++
		c.args, c.closed = nil, true
		if err := emit(loom.Event{Kind: loom.EventPartStop, Index: c.part}); err != nil {
			return err
		}
	}
	return nil
}
