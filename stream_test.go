package loom_test

import (
	"bytes"
	"context"
	"errors"
	"io"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

type flushWriter struct {
	bytes.Buffer
	flushes int
}

func (w *flushWriter) Flush() { w.flushes++ }

type flushErrWriter struct {
	bytes.Buffer
	flushes int
}

func (w *flushErrWriter) Flush() error { w.flushes++; return nil }

func TestStreamPassthrough(t *testing.T) {
	in := fixture(t, openai.Dialect, "stream.sse")
	for _, include := range []bool{false, true} {
		var w flushWriter
		u, err := loom.TranslateStream(context.Background(), bytes.NewReader(in), openai.Dialect, openai.Compat, &w, loom.Options{IncludeUsage: include})
		if err != nil {
			t.Fatal(err)
		}
		if u.Output != 52 || u.CacheRead != 200 {
			t.Errorf("usage %+v", u)
		}
		hasUsage := strings.Contains(w.String(), `"choices":[]`)
		if hasUsage != include {
			t.Errorf("include=%v: usage chunk forwarded=%v", include, hasUsage)
		}
		if w.flushes == 0 {
			t.Error("not flushed")
		}
	}
	var w flushErrWriter
	in = fixture(t, anthropic.Dialect, "stream.sse")
	u, err := loom.TranslateStream(context.Background(), bytes.NewReader(in), anthropic.Dialect, anthropic.Dialect, &w, loom.Options{})
	if err != nil || u.Output != 52 || w.flushes == 0 {
		t.Fatalf("anthropic passthrough: %+v %v %d", u, err, w.flushes)
	}
	if !strings.Contains(w.String(), "event: ping\ndata: {\"type\":\"ping\"}\n\n") {
		t.Error("ping not forwarded")
	}
	// Multi-line data and malformed events pass through.
	var out bytes.Buffer
	if _, err := loom.TranslateStream(context.Background(), strings.NewReader("data: a\ndata: b\n\ndata: {bad\n\n"), anthropic.Dialect, anthropic.Dialect, &out, loom.Options{}); !errors.Is(err, loom.ErrTruncated) {
		t.Fatal(err)
	}
	if !strings.HasPrefix(out.String(), "data: a\ndata: b\n\ndata: {bad\n\nevent: error") {
		t.Errorf("got %q", out.String())
	}
}

type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, errors.New("client gone") }

func TestStreamFailures(t *testing.T) {
	boom := errors.New("connection reset")
	in := io.MultiReader(strings.NewReader("data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n"), iotest.ErrReader(boom))
	var out bytes.Buffer
	_, err := loom.TranslateStream(context.Background(), in, openai.Dialect, anthropic.Dialect, &out, loom.Options{})
	if !errors.Is(err, boom) {
		t.Fatalf("err = %v", err)
	}
	if !strings.Contains(out.String(), "event: error") || strings.Contains(out.String(), "message_stop") {
		t.Errorf("no error event:\n%s", out.String())
	}

	_, err = loom.TranslateStream(context.Background(), strings.NewReader("data: {nope\n\n"), openai.Dialect, anthropic.Dialect, &out, loom.Options{})
	if !errors.Is(err, loom.ErrMalformed) {
		t.Errorf("malformed: %v", err)
	}
	_, err = loom.TranslateStream(context.Background(), iotest.ErrReader(boom), openai.Dialect, openai.Dialect, &out, loom.Options{})
	if !errors.Is(err, boom) {
		t.Errorf("passthrough read error: %v", err)
	}
	_, err = loom.TranslateStream(context.Background(), strings.NewReader("data: x\n\n"), openai.Dialect, openai.Dialect, failWriter{}, loom.Options{})
	if err == nil {
		t.Error("passthrough write error ignored")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	for _, to := range []loom.Dialect{openai.Dialect, anthropic.Dialect} {
		if _, err := loom.TranslateStream(ctx, strings.NewReader("data: x\n\n"), openai.Dialect, to, &out, loom.Options{}); !errors.Is(err, context.Canceled) {
			t.Errorf("canceled: %v", err)
		}
	}
	for _, d := range dialects {
		if _, err := loom.TranslateStream(context.Background(), bytes.NewReader(fixture(t, d, "stream.sse")), d, anthropic.Dialect, failWriter{}, loom.Options{}); err == nil {
			t.Errorf("%s: write error ignored", d.Name())
		}
	}
}

// TestUpstreamErrorEvents translates each dialect's mid-stream error event
// into every dialect.
func TestUpstreamErrorEvents(t *testing.T) {
	errs := map[string]string{
		"openai":    "data: {\"error\":{\"message\":\"boom\",\"type\":\"server_error\"}}\n\n",
		"anthropic": "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"model\":\"c\",\"usage\":{\"input_tokens\":1}}}\n\nevent: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"boom\"}}\n\n",
		"responses": "data: {\"type\":\"response.created\",\"response\":{\"id\":\"r\",\"model\":\"g\"}}\n\ndata: {\"type\":\"response.failed\",\"response\":{\"id\":\"r\",\"status\":\"failed\",\"error\":{\"code\":\"server_is_overloaded\",\"message\":\"boom\"},\"usage\":{\"input_tokens\":4,\"output_tokens\":0}}}\n\n",
		"gemini":    "data: {\"error\":{\"code\":503,\"message\":\"boom\",\"status\":\"UNAVAILABLE\"}}\n\n",
	}
	for _, from := range dialects {
		for _, to := range dialects {
			if loom.Same(from, to) {
				continue
			}
			var out bytes.Buffer
			if _, err := loom.TranslateStream(context.Background(), strings.NewReader(errs[from.Name()]), from, to, &out, loom.Options{}); err == nil {
				t.Fatalf("%s to %s: %v", from.Name(), to.Name(), err)
			}
			if !strings.Contains(out.String(), "boom") {
				t.Errorf("%s to %s: error lost:\n%s", from.Name(), to.Name(), out.String())
			}
		}
		c := collect(t, from, []byte(errs[from.Name()]))
		if len(c.errs) != 1 || c.errs[0].Message != "boom" {
			t.Errorf("%s: errors %+v", from.Name(), c.errs)
		}
	}
	c := collect(t, responses.Dialect, []byte("data: {\"type\":\"error\",\"code\":\"rate_limit_exceeded\",\"message\":\"slow\"}\n\ndata: {\"type\":\"response.failed\"}\n\n"))
	if len(c.errs) != 2 || c.errs[0].Kind != loom.ErrorRateLimit {
		t.Errorf("responses error events: %+v", c.errs)
	}
}

// TestEmptyStreams closes each encoder without events and each decoder
// without input.
func TestEmptyStreams(t *testing.T) {
	for _, d := range dialects {
		var out bytes.Buffer
		enc := d.NewStreamEncoder(&out, nil)
		if err := enc.Close(); err != nil {
			t.Fatal(err)
		}
		c := collect(t, d, out.Bytes())
		if c.text != "" || (d.Name() != "gemini" && c.starts != 1) {
			t.Errorf("%s: %+v\n%s", d.Name(), c, out.String())
		}
		if err := d.NewStreamDecoder().Close(func(loom.Event) error { return errors.New("no events expected") }); !errors.Is(err, loom.ErrTruncated) {
			t.Errorf("%s: empty decoder emitted: %v", d.Name(), err)
		}
	}
}

// TestDecoderTolerance feeds decoders streams that skip steps.
func TestDecoderTolerance(t *testing.T) {
	cases := []struct {
		d    loom.Dialect
		in   string
		text string
		args string
		stop loom.StopReason
	}{
		{openai.Dialect, "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}},{\"index\":1,\"delta\":{\"content\":\"skip\"}}]}\n\ndata: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"refusal\":\"no\"}}]}\n\ndata: [DONE]\n\n", "ano", "", loom.StopEnd},
		{openai.Dialect, "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"id\":\"x\",\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}},{\"id\":\"y\",\"function\":{\"name\":\"g\",\"arguments\":\"[]\"}}]},\"finish_reason\":\"length\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3}}\n\ndata: [DONE]\n\ndata: {\"ignored\":true}\n\n", "", "{}[]", loom.StopMaxTokens},
		{anthropic.Dialect, "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"m\"}}\n\nevent: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"pre\"}}\n\nevent: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"web_search_tool_result\"}}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"hidden\"}}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\nevent: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"server_tool_use\",\"id\":\"s\",\"name\":\"code_execution\",\"input\":{\"q\":1}}}\n\nevent: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":3,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"t\"}}\n\nevent: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":4}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0}\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":7}\n\nevent: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"max_tokens\"},\"usage\":{\"input_tokens\":5,\"cache_read_input_tokens\":2,\"cache_creation_input_tokens\":1,\"output_tokens\":9}}\n\nevent: error\ndata: {\"type\":\"error\"}\n\ndata: {\"type\":\"message_stop\"}\n\n", "pre", `{"q":1}`, loom.StopMaxTokens},
		{responses.Dialect, "data: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"content_index\":0,\"delta\":\"x\"}\n\ndata: {\"type\":\"response.created\"}\n\ndata: {\"type\":\"response.output_item.added\"}\n\ndata: {\"type\":\"response.function_call_arguments.delta\",\"output_index\":5,\"delta\":\"lost\"}\n\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"call_id\":\"c\",\"name\":\"f\",\"arguments\":\"{\\\"z\\\":1}\"}}\n\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":2,\"summary_index\":0,\"delta\":\"a\"}\n\ndata: {\"type\":\"response.reasoning_summary_text.delta\",\"output_index\":2,\"summary_index\":1,\"delta\":\"b\"}\n\ndata: {\"type\":\"response.output_item.done\",\"output_index\":3,\"item\":{\"type\":\"reasoning\"}}\n\ndata: {\"type\":\"response.output_item.done\",\"output_index\":4,\"item\":{\"type\":\"reasoning\",\"encrypted_content\":\"e\"}}\n\ndata: {\"type\":\"response.output_item.done\"}\n\ndata: {\"type\":\"response.incomplete\",\"response\":{\"status\":\"incomplete\",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}}}\n\ndata: [DONE]\n\n", "x", `{"z":1}`, loom.StopMaxTokens},
		{gemini.Dialect, "data: {\"candidates\":[{\"content\":{\"parts\":[{\"thoughtSignature\":\"s0\"},{\"text\":\"a\"},{\"text\":\"\",\"thoughtSignature\":\"s1\"},{\"functionCall\":{\"id\":\"c1\",\"name\":\"f\"}}]}}]}\n\ndata: {\"promptFeedback\":{\"blockReason\":\"SAFETY\"},\"candidates\":[]}\n\ndata: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"after\"}]}}]}\n\n", "a", "", loom.StopContentFilter},
	}
	for i, c := range cases {
		got := collect(t, c.d, []byte(c.in))
		if got.text != c.text || got.args != c.args || got.stop != c.stop {
			t.Errorf("case %d (%s): %+v", i, c.d.Name(), got)
		}
	}
}

// TestEncoderTolerance sends encoders events without the parts they
// belong to.
func TestEncoderTolerance(t *testing.T) {
	events := []loom.Event{
		{Kind: loom.EventText, Index: 4, Text: "a"},
		{Kind: loom.EventThinking, Index: 5, Text: "t"},
		{Kind: loom.EventArgs, Index: 6, Text: "{}"},
		{Kind: loom.EventSignature, Index: 6, Signature: loom.Signature{Origin: "z", Value: "v"}},
		{Kind: loom.EventStart, ID: "late"},
		{Kind: loom.EventStop, Stop: loom.StopSequence, StopSequence: "END"},
		{Kind: loom.EventError, Err: &loom.Error{Kind: loom.ErrorRateLimit, Message: "slow"}},
	}
	for _, d := range dialects {
		var out bytes.Buffer
		enc := d.NewStreamEncoder(&out, &loom.Options{Model: "alias"})
		for _, e := range events {
			if err := enc.Encode(e); err != nil {
				t.Fatalf("%s: %v", d.Name(), err)
			}
		}
		if err := enc.Close(); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(out.String(), "slow") {
			t.Errorf("%s: %s", d.Name(), out.String())
		}
	}
}

func TestTruncationAndFailedEncoders(t *testing.T) {
	for _, d := range dialects {
		for _, to := range dialects {
			var out bytes.Buffer
			_, err := loom.TranslateStream(t.Context(), strings.NewReader("data: {}\n\n"), d, to, &out, loom.Options{})
			if !errors.Is(err, loom.ErrTruncated) || strings.Contains(out.String(), "[DONE]") || !strings.Contains(out.String(), "upstream stream failed") {
				t.Errorf("%s to %s treated EOF as success", d.Name(), to.Name())
			}
		}
		var out bytes.Buffer
		enc := d.NewStreamEncoder(&out, nil)
		if err := enc.Encode(loom.Event{Kind: loom.EventError, Err: &loom.Error{Message: "failed"}}); err != nil {
			t.Fatal(err)
		}
		size := out.Len()
		if err := enc.Close(); err != nil || out.Len() != size {
			t.Errorf("%s wrote success after error", d.Name())
		}
	}
}

func TestAnthropicPartStopOrder(t *testing.T) {
	var in strings.Builder
	in.WriteString("data: {\"type\":\"message_start\",\"message\":{}}\n\n")
	for _, index := range []string{"2", "1", "0"} {
		in.WriteString("data: {\"type\":\"content_block_start\",\"index\":" + index + ",\"content_block\":{\"type\":\"text\"}}\n\n")
	}
	in.WriteString("data: {\"type\":\"message_stop\"}\n\n")
	var events []loom.Event
	_, err := loom.TranslateStream(t.Context(), strings.NewReader(in.String()), anthropic.Dialect, recordDialect{anthropic.Dialect, recorder{&events}}, io.Discard, loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, e := range events {
		if e.Kind == loom.EventPartStop {
			if e.Index != n {
				t.Fatal(e.Index, n)
			}
			n++
		}
	}
	if n != 3 {
		t.Fatal(n)
	}
}

func TestChatFinishAndProviderError(t *testing.T) {
	for _, to := range dialects {
		_, err := loom.TranslateStream(t.Context(), strings.NewReader("data: {\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n"), openai.Dialect, to, io.Discard, loom.Options{})
		if err != nil {
			t.Error(err)
		}
		_, err = loom.TranslateStream(t.Context(), strings.NewReader("data: {\"error\":{\"type\":\"invalid_request_error\",\"code\":\"bad_field\",\"message\":\"bad\"}}\n\n"), openai.Dialect, to, io.Discard, loom.Options{})
		if e, ok := errors.AsType[*loom.Error](err); !ok || e.Kind != loom.ErrorInvalidRequest {
			t.Error(err)
		}
	}
}

// A usage-only chunk is held back however the upstream spaces its JSON,
// and a chunk whose content merely mentions "choices":[] still passes.
func TestStreamPassthroughUsageChunkSpacing(t *testing.T) {
	in := "data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\\\"choices\\\":[]\"}}]}\n\n" +
		"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
		"data: {\"id\": \"c\", \"choices\" : [ ], \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 4, \"total_tokens\": 7}}\n\n" +
		"data: [DONE]\n\n"
	var w bytes.Buffer
	u, err := loom.TranslateStream(context.Background(), strings.NewReader(in), openai.Dialect, openai.Dialect, &w, loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if u.Output != 4 {
		t.Errorf("usage %+v", u)
	}
	if strings.Contains(w.String(), `"usage"`) {
		t.Errorf("usage chunk forwarded: %s", w.String())
	}
	if !strings.Contains(w.String(), `\"choices\":[]`) || !strings.Contains(w.String(), "[DONE]") {
		t.Errorf("content chunk held back: %s", w.String())
	}
}

// An error event built without its error is encoded as a server error
// instead of panicking.
func TestStreamEncoderNilError(t *testing.T) {
	for _, d := range []loom.Dialect{responses.Dialect, anthropic.Dialect, openai.Dialect, gemini.Dialect} {
		var w bytes.Buffer
		enc := d.NewStreamEncoder(&w, &loom.Options{})
		if err := enc.Encode(loom.Event{Kind: loom.EventError}); err != nil {
			t.Fatalf("%s: %v", d.Name(), err)
		}
		if !strings.Contains(w.String(), "stream failed") {
			t.Errorf("%s: %s", d.Name(), w.String())
		}
	}
}

// Collecting a long stream of small deltas joins them in order.
func TestCollectStreamManyDeltas(t *testing.T) {
	var in strings.Builder
	in.WriteString("data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n")
	for range 1000 {
		in.WriteString("data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ab\"}}]}\n\n")
	}
	in.WriteString("data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	resp, err := loom.CollectStream(strings.NewReader(in.String()), openai.Dialect)
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Parts) != 1 || resp.Parts[0].Text != strings.Repeat("ab", 1000) {
		t.Fatalf("parts %d, text %d bytes", len(resp.Parts), len(resp.Parts[0].Text))
	}
}

// Arguments for a tool call that was never opened are dropped rather than
// attached to another call.
func TestOpenAIArgsWithoutPartStart(t *testing.T) {
	var w bytes.Buffer
	enc := openai.Dialect.NewStreamEncoder(&w, &loom.Options{})
	for _, ev := range []loom.Event{
		{Kind: loom.EventStart, ID: "c", Model: "m"},
		{Kind: loom.EventPartStart, Index: 0, Part: loom.PartToolCall, ID: "t0", Name: "a"},
		{Kind: loom.EventArgs, Index: 5, Text: `{"stray":1}`},
		{Kind: loom.EventArgs, Index: 0, Text: `{}`},
	} {
		if err := enc.Encode(ev); err != nil {
			t.Fatal(err)
		}
	}
	if strings.Contains(w.String(), "stray") {
		t.Fatalf("stray arguments forwarded: %s", w.String())
	}
}
