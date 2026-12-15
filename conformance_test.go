package loom_test

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"errors"
	"io"
	"slices"
	"strings"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/openai"
)

//go:fix inline
func ptr[T any](v T) *T { return new(v) }

// richRequest uses every feature of the neutral form.
func richRequest() *loom.Request {
	img := func(m loom.Media) loom.Part { return loom.Part{Kind: loom.PartImage, Media: &m} }
	file := func(m loom.Media) loom.Part { return loom.Part{Kind: loom.PartFile, Media: &m} }
	return &loom.Request{
		Model:       "m",
		System:      []loom.Part{{Kind: loom.PartText, Text: "sys", Cache: &loom.Cache{TTL: "1h"}}, loom.Text("more"), img(loom.Media{MIMEType: "image/png", Data: "AA=="})},
		MaxTokens:   0,
		Temperature: new(0.5),
		TopP:        new(0.9),
		TopK:        new(40),
		Stop:        []string{"END"},
		Reasoning:   &loom.Reasoning{Effort: "high"},
		Format:      &loom.Format{Kind: loom.FormatJSON},
		Stream:      true,
		User:        "u1",
		Tools: []loom.Tool{
			{Name: "f", Description: "d", Parameters: jsontext.Value(`{"type":"object"}`), Strict: new(true), Cache: &loom.Cache{}},
			{Name: "g"},
		},
		ToolChoice:        &loom.ToolChoice{Mode: loom.ToolNamed, Name: "f"},
		ParallelToolCalls: new(false),
		Messages: []loom.Message{
			user(loom.Text("hi"),
				img(loom.Media{URL: "https://x/y.png", Detail: "low"}),
				img(loom.Media{FileID: "file-1"}),
				img(loom.Media{}),
				file(loom.Media{MIMEType: "application/pdf", Data: "JVBE", Filename: "a.pdf"}),
				file(loom.Media{URL: "https://x/a.pdf"}),
				file(loom.Media{FileID: "file-2"}),
				file(loom.Media{}),
				loom.Text("")),
			assistant(
				loom.Part{Kind: loom.PartThinking, Text: "t1", Signature: loom.Signature{Origin: "anthropic", Value: "sigA"}},
				loom.Part{Kind: loom.PartRedactedThinking, Signature: loom.Signature{Origin: "anthropic", Value: "redA"}},
				loom.Part{Kind: loom.PartThinking, Text: "t2", Signature: loom.Signature{Origin: "responses", Value: "rs_1|encR"}},
				loom.Part{Kind: loom.PartThinking, Text: "t3", Signature: loom.Signature{Origin: "gemini", Value: "sigG"}},
				loom.Text("calling"),
				img(loom.Media{URL: "https://x/out.png"}),
				loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: "call.1", Name: "f", Args: jsontext.Value(`{"a":1}`)}, Signature: loom.Signature{Origin: "gemini", Value: "sigC"}},
				loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: "call_2", Name: "g", Args: jsontext.Value(`[1]`)}},
			),
			user(
				loom.Part{Kind: loom.PartToolResult, ToolResult: &loom.ToolResult{CallID: "call_2", Content: []loom.Part{loom.Text(`{"ok":true}`)}}},
				loom.Part{Kind: loom.PartToolResult, ToolResult: &loom.ToolResult{CallID: "call.1", IsError: true, Content: []loom.Part{loom.Text("failed"), img(loom.Media{MIMEType: "image/png", Data: "AA=="})}}},
				loom.Text("thanks"),
			),
			assistant(loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: "", Name: "g"}}),
			user(loom.Part{Kind: loom.PartToolResult, ToolResult: &loom.ToolResult{CallID: "", IsError: true}}),
		},
		Extra: loom.Extra{Dialect: "other", Members: map[string]jsontext.Value{"seed": jsontext.Value("1"), "n": jsontext.Value("2")}},
	}
}

// TestEncodeRichRequest encodes a request with every feature for each
// dialect, records what each one drops, and checks that the output decodes.
func TestEncodeRichRequest(t *testing.T) {
	all := append(slices.Clone(dialects), openai.Compat)
	want := map[string][]string{
		"openai":    {"top_k", "assistant image", "image file_id", "image file_id", "file url", "file url", "tool result image", "other n", "other seed"},
		"responses": {"top_k", "stop sequences", "system image", "assistant image", "other n", "other seed"},
		"anthropic": {"sampling with thinking", "json mode", "thinking without signed history", "other n", "other seed"},
		"gemini":    {"tool result image", "other n", "other seed"},
	}
	for i, d := range all {
		var lost []string
		opts := &loom.Options{Loss: func(f string) error { lost = append(lost, f); return nil }}
		body, err := d.EncodeRequest(richRequest(), opts)
		if err != nil {
			t.Fatalf("%s: %v", d.Name(), err)
		}
		if i < len(dialects) {
			w := want[d.Name()]
			slices.Sort(w)
			slices.Sort(lost)
			if !slices.Equal(lost, w) {
				t.Errorf("%s lost %q, want %q", d.Name(), lost, w)
			}
		}
		back, err := d.DecodeRequest(body)
		if err != nil {
			t.Fatalf("%s decode: %v\n%s", d.Name(), err, body)
		}
		if len(back.Messages) == 0 || len(back.Tools) != 2 {
			t.Errorf("%s: decoded %d messages, %d tools", d.Name(), len(back.Messages), len(back.Tools))
		}
		// Strict refuses the first loss.
		if _, err := d.EncodeRequest(richRequest(), &loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
			t.Errorf("%s strict: %v", d.Name(), err)
		}
	}
}

// TestSignatureRoundTrip checks that thinking from one provider survives a
// client of another dialect and goes back to its provider unchanged.
func TestSignatureRoundTrip(t *testing.T) {
	for _, upstream := range dialects {
		for _, client := range dialects {
			if loom.Same(upstream, client) || upstream.Name() == "openai" || client.Name() == "openai" {
				continue
			}
			sig := loom.Signature{Origin: upstream.Name(), Value: "SIG-" + upstream.Name()}
			if upstream.Name() == "responses" {
				sig.Value = "rs_9|ENC"
			}
			resp := &loom.Response{ID: "r", Model: "m", Stop: loom.StopToolUse, Parts: []loom.Part{
				{Kind: loom.PartThinking, Text: "think", Signature: sig},
				{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: "call_1", Name: "f", Args: jsontext.Value(`{}`)}},
			}}
			body, err := client.EncodeResponse(resp, nil)
			if err != nil {
				t.Fatal(err)
			}
			got, err := client.DecodeResponse(body)
			if err != nil {
				t.Fatal(err)
			}
			if got.Parts[0].Signature != sig {
				t.Errorf("%s via %s: signature %+v, want %+v\n%s", upstream.Name(), client.Name(), got.Parts[0].Signature, sig, body)
			}
			// The client sends the turn back; the upstream gets its token.
			req := &loom.Request{Model: "m", Reasoning: &loom.Reasoning{BudgetTokens: 2048}, Messages: []loom.Message{
				user(loom.Text("q")), {Role: loom.RoleAssistant, Parts: got.Parts},
				user(loom.Part{Kind: loom.PartToolResult, ToolResult: &loom.ToolResult{CallID: "call_1", Name: "f", Content: []loom.Part{loom.Text("r")}}}),
			}}
			out, err := upstream.EncodeRequest(req, nil)
			if err != nil {
				t.Fatal(err)
			}
			want := sig.Value
			if upstream.Name() == "responses" {
				want = "ENC"
			}
			if !bytes.Contains(out, []byte(want)) || bytes.Contains(out, []byte("loom1:")) {
				t.Errorf("%s via %s: request lost the signature:\n%s", upstream.Name(), client.Name(), out)
			}
		}
	}
}

func TestSignature(t *testing.T) {
	s := loom.Signature{Origin: "anthropic", Value: "abc"}
	if s.Wrap("anthropic") != "abc" || s.Wrap("gemini") != "loom1:anthropic:abc" {
		t.Error("Wrap")
	}
	if v, ok := s.For("anthropic"); !ok || v != "abc" {
		t.Error("For own")
	}
	if _, ok := s.For("gemini"); ok {
		t.Error("For foreign")
	}
	if loom.ParseSignature("gemini", "loom1:anthropic:abc") != s {
		t.Error("Parse envelope")
	}
	if got := loom.ParseSignature("gemini", "loom1:bad"); got.Origin != "gemini" {
		t.Errorf("Parse broken envelope: %+v", got)
	}
	if !loom.ParseSignature("x", "").IsZero() || (loom.Signature{}).Wrap("x") != "" {
		t.Error("empty")
	}
}

// TestStopReasons encodes a response with each stop reason in each dialect
// and decodes it back.
func TestStopReasons(t *testing.T) {
	stops := []loom.StopReason{loom.StopEnd, loom.StopMaxTokens, loom.StopSequence, loom.StopToolUse, loom.StopContentFilter, loom.StopRefusal, loom.StopPause}
	for _, d := range dialects {
		for _, s := range stops {
			resp := &loom.Response{ID: "r1", Model: "m", Created: 1, Stop: s, StopSequence: "", Parts: []loom.Part{loom.Text("x")}}
			if s == loom.StopSequence {
				resp.StopSequence = "END"
			}
			if s == loom.StopToolUse {
				resp.Parts = append(resp.Parts, loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: "c", Name: "f"}})
			}
			body, err := d.EncodeResponse(resp, nil)
			if err != nil {
				t.Fatal(err)
			}
			got, err := d.DecodeResponse(body)
			if err != nil {
				t.Fatal(err)
			}
			if got.Stop != expectedStop(d.Name(), s) {
				t.Errorf("%s %v: decoded %v\n%s", d.Name(), s, got.Stop, body)
			}
		}
	}
	if loom.StopReason(99).String() != "unknown" || loom.StopPause.String() != "pause" || loom.PartKind(99).String() != "unknown" {
		t.Error("String")
	}
}

func expectedStop(dialect string, s loom.StopReason) loom.StopReason {
	switch dialect {
	case "anthropic":
		if s == loom.StopContentFilter {
			return loom.StopRefusal
		}
		return s
	case "openai":
		switch s {
		case loom.StopSequence, loom.StopPause:
			return loom.StopEnd
		case loom.StopRefusal:
			return loom.StopRefusal
		}
		return s
	case "responses":
		switch s {
		case loom.StopSequence, loom.StopPause:
			return loom.StopEnd
		}
		return s
	}
	switch s {
	case loom.StopSequence, loom.StopPause:
		return loom.StopEnd
	case loom.StopRefusal:
		return loom.StopContentFilter
	}
	return s
}

// TestStreamEncoderDecoder writes a synthetic event sequence with each
// encoder and reads it back with the same dialect's decoder.
func TestStreamEncoderDecoder(t *testing.T) {
	events := []loom.Event{
		{Kind: loom.EventStart, ID: "id1", Model: "m", Created: 5},
		{Kind: loom.EventUsage, Usage: loom.Usage{Input: 3}},
		{Kind: loom.EventPartStart, Index: 0, Part: loom.PartThinking},
		{Kind: loom.EventThinking, Index: 0, Text: "hmm"},
		{Kind: loom.EventSignature, Index: 0, Signature: loom.Signature{Origin: "x", Value: "s"}},
		{Kind: loom.EventPartStop, Index: 0},
		{Kind: loom.EventPartStart, Index: 1, Part: loom.PartRedactedThinking, Signature: loom.Signature{Origin: "x", Value: "r"}},
		{Kind: loom.EventPartStop, Index: 1},
		{Kind: loom.EventText, Index: 2, Text: "Hello"},
		{Kind: loom.EventText, Index: 2, Text: " world"},
		{Kind: loom.EventPartStop, Index: 2},
		{Kind: loom.EventPartStart, Index: 3, Part: loom.PartToolCall, Name: "f"},
		{Kind: loom.EventArgs, Index: 3, Text: `{"a":`},
		{Kind: loom.EventArgs, Index: 3, Text: `1}`},
		{Kind: loom.EventSignature, Index: 3, Signature: loom.Signature{Origin: "gemini", Value: "g"}},
		{Kind: loom.EventPartStop, Index: 3},
		{Kind: loom.EventPartStop, Index: 9},
		{Kind: loom.EventStop, Stop: loom.StopToolUse},
		{Kind: loom.EventUsage, Usage: loom.Usage{Input: 3, Output: 7, Reasoning: 2}},
	}
	for _, d := range dialects {
		var buf bytes.Buffer
		enc := d.NewStreamEncoder(&buf, &loom.Options{IncludeUsage: true})
		for _, e := range events {
			if err := enc.Encode(e); err != nil {
				t.Fatal(err)
			}
		}
		if err := enc.Close(); err != nil {
			t.Fatal(err)
		}
		if err := enc.Close(); err != nil {
			t.Fatal(err)
		}
		r := collect(t, d, buf.Bytes())
		if r.text != "Hello world" || r.args != `{"a":1}` || r.stop != loom.StopToolUse || r.usage.Output != 7 || r.name != "f" {
			t.Errorf("%s: %+v\n%s", d.Name(), r, buf.String())
		}
		if !strings.Contains(r.thinking, "hmm") {
			t.Errorf("%s: thinking %q", d.Name(), r.thinking)
		}
	}
}

type collected struct {
	id, model, text, thinking, args, name string
	stop                                  loom.StopReason
	usage                                 loom.Usage
	errs                                  []*loom.Error
	starts                                int
}

func collect(t *testing.T, d loom.Dialect, stream []byte) collected {
	t.Helper()
	var c collected
	var buf bytes.Buffer
	var events []loom.Event
	enc := recorder{&events}
	if _, err := loom.TranslateStream(context.Background(), bytes.NewReader(stream), d, recordDialect{d, enc}, &buf, loom.Options{}); err != nil {
		if _, ok := err.(*loom.Error); !ok {
			t.Fatalf("%s: %v", d.Name(), err)
		}
	}
	for _, e := range events {
		switch e.Kind {
		case loom.EventStart:
			c.starts++
			c.id, c.model = e.ID, e.Model
		case loom.EventText:
			c.text += e.Text
		case loom.EventThinking:
			c.thinking += e.Text
		case loom.EventArgs:
			c.args += e.Text
		case loom.EventPartStart:
			if e.Part == loom.PartToolCall {
				c.name = e.Name
			}
		case loom.EventStop:
			c.stop = e.Stop
		case loom.EventUsage:
			c.usage = e.Usage
		case loom.EventError:
			c.errs = append(c.errs, e.Err)
		}
	}
	return c
}

// recordDialect is a dialect whose stream encoder records events.
type recordDialect struct {
	loom.Dialect
	rec recorder
}

func (recordDialect) Name() string { return "record" }

func (r recordDialect) NewStreamEncoder(w io.Writer, opts *loom.Options) loom.StreamEncoder {
	return r.rec
}

type recorder struct{ events *[]loom.Event }

func (r recorder) Encode(e loom.Event) error { *r.events = append(*r.events, e); return nil }
func (r recorder) Close() error              { return nil }
