package loom_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
	"github.com/luminyra/trans/sse"
)

// frames renders events as a stream of data lines.
func frames(events ...string) string { return "data: " + strings.Join(events, "\n\ndata: ") + "\n\n" }

func sseEvent(data string) sse.Event { return sse.Event{Data: []byte(data)} }

type streamed struct {
	out   string
	usage loom.Usage
	sum   loom.Summary
	lost  []string
	err   error
}

func stream(in string, from, to loom.Dialect) streamed {
	var s streamed
	var b bytes.Buffer
	s.usage, s.err = loom.TranslateStream(context.Background(), strings.NewReader(in), from, to, &b, loom.Options{IncludeUsage: true, Summary: &s.sum,
		Loss: func(f string) error { s.lost = append(s.lost, f); return nil }})
	s.out = b.String()
	return s
}

// request translates a body and returns the result with the losses.
func request(t *testing.T, body string, from, to loom.Dialect) (string, []string) {
	t.Helper()
	var lost []string
	out, err := loom.TranslateRequest([]byte(body), from, to, loom.Options{Loss: func(f string) error { lost = append(lost, f); return nil }})
	if err != nil {
		t.Fatalf("%s to %s: %v", from.Name(), to.Name(), err)
	}
	return string(out), lost
}

func contains(t *testing.T, s string, want ...string) {
	t.Helper()
	for _, w := range want {
		if !strings.Contains(s, w) {
			t.Errorf("no %s in\n%s", w, s)
		}
	}
}

func lacks(t *testing.T, s string, not ...string) {
	t.Helper()
	for _, n := range not {
		if strings.Contains(s, n) {
			t.Errorf("unexpected %s in\n%s", n, s)
		}
	}
}

// message_delta repeats the cache writes without their lifetimes.
func TestCacheWriteLifetimeSurvivesDelta(t *testing.T) {
	cases := []struct {
		start, delta        string
		want5m, want1h, out int64
	}{
		{`"cache_creation_input_tokens":100,"cache_creation":{"ephemeral_1h_input_tokens":100}`, `"cache_creation_input_tokens":100`, 0, 100, 9},
		{`"cache_creation_input_tokens":100,"cache_creation":{"ephemeral_5m_input_tokens":30,"ephemeral_1h_input_tokens":70}`, `"cache_creation_input_tokens":100`, 30, 70, 9},
		{`"cache_creation_input_tokens":100,"cache_creation":{"ephemeral_1h_input_tokens":100}`, `"cache_creation_input_tokens":150`, 0, 150, 9},
		{`"cache_creation_input_tokens":100,"cache_creation":{"ephemeral_5m_input_tokens":30,"ephemeral_1h_input_tokens":70}`, `"cache_creation_input_tokens":110`, 40, 70, 9},
		{`"cache_creation_input_tokens":100,"cache_creation":{"ephemeral_1h_input_tokens":100}`, `"cache_creation_input_tokens":200,"cache_creation":{"ephemeral_5m_input_tokens":60,"ephemeral_1h_input_tokens":140}`, 60, 140, 9},
		{`"input_tokens":1`, `"cache_creation_input_tokens":50`, 50, 0, 9},
	}
	for _, c := range cases {
		in := frames(`{"type":"message_start","message":{"id":"m","usage":{`+c.start+`}}}`,
			`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{`+c.delta+`,"output_tokens":9}}`, `{"type":"message_stop"}`)
		for _, to := range []loom.Dialect{anthropic.Dialect, openai.Dialect} {
			s := stream(in, anthropic.Dialect, to)
			if u := s.usage; s.err != nil || u.CacheWrite5m != c.want5m || u.CacheWrite1h != c.want1h || u.Output != c.out {
				t.Errorf("%s then %s: %+v %v", c.start, c.delta, u, s.err)
			}
		}
	}
}

// The items of a response may have shapes loom does not know. They must not
// cost the usage, nor turn a complete stream into a failed one.
func TestResponsesUnknownItemShapes(t *testing.T) {
	for name, item := range map[string]string{
		"tool search": `{"type":"tool_search_call","call_id":"c","execution":"client","arguments":{"query":"x"}}`,
		"unreadable":  `{"type":"future_call","summary":{"not":"a list"}}`,
	} {
		in := frames(`{"type":"response.created","response":{"id":"r"}}`,
			`{"type":"response.completed","response":{"id":"r","model":"m","status":"completed","output":[`+item+`],"usage":{"input_tokens":1000,"output_tokens":50}}}`)
		s := stream(in, responses.Dialect, responses.Dialect)
		if s.err != nil || s.usage.Input != 1000 || s.usage.Output != 50 || s.sum.RawStop != "completed" || s.out != in {
			t.Errorf("%s: %+v", name, s)
		}
		if s := stream(in, responses.Dialect, openai.Dialect); s.err != nil || s.usage.Input != 1000 {
			t.Errorf("%s translated: %+v", name, s)
		}
	}
	bad := stream(frames(`{"type":"response.created","response":{"id":5}}`), responses.Dialect, openai.Dialect)
	if !errors.Is(bad.err, loom.ErrMalformed) {
		t.Errorf("malformed event: %v", bad.err)
	}
	out, lost := request(t, `{"model":"m","input":[{"type":"tool_search_call","call_id":"c","arguments":{"query":"x"}},{"role":"user","content":"hi"}]}`, responses.Dialect, openai.Compat)
	contains(t, out, `"hi"`)
	if !slices.Contains(lost, "responses unsupported tool_search_call") {
		t.Errorf("lost %q", lost)
	}
}

func TestResponsesCacheWrites(t *testing.T) {
	u, err := responses.Dialect.ResponseUsage([]byte(`{"status":"completed","output":[],"usage":{"input_tokens":1000,"input_tokens_details":{"cached_tokens":100,"cache_write_tokens":800},"output_tokens":5}}`))
	if want := (loom.Usage{Input: 100, CacheRead: 100, CacheWrite5m: 800, Output: 5}); err != nil || u != want {
		t.Errorf("%+v %v", u, err)
	}
}

// xAI counts reasoning beside the completion; everyone else counts it in.
func TestReasoningOutsideCompletion(t *testing.T) {
	cases := []struct {
		usage             string
		output, reasoning int64
	}{
		{`"prompt_tokens":32,"completion_tokens":9,"total_tokens":135,"completion_tokens_details":{"reasoning_tokens":94}`, 103, 94},
		{`"prompt_tokens":32,"completion_tokens":103,"total_tokens":135,"completion_tokens_details":{"reasoning_tokens":94}`, 103, 94},
		{`"prompt_tokens":32,"completion_tokens":103,"completion_tokens_details":{"reasoning_tokens":94}`, 103, 94},
		{`"prompt_tokens":32,"completion_tokens":9,"total_tokens":99,"completion_tokens_details":{"reasoning_tokens":94}`, 9, 94},
		{`"prompt_tokens":32,"completion_tokens":9,"total_tokens":41,"completion_tokens_details":{"reasoning_tokens":0}`, 9, 0},
	}
	for _, c := range cases {
		u, err := openai.Compat.ResponseUsage([]byte(`{"choices":[{}],"usage":{` + c.usage + `}}`))
		if err != nil || u.Output != c.output || u.Reasoning != c.reasoning {
			t.Errorf("%s: %+v %v", c.usage, u, err)
		}
		s := stream(frames(`{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}],"usage":{`+c.usage+`}}`), openai.Compat, gemini.Dialect)
		if s.usage != u {
			t.Errorf("%s stream: %+v", c.usage, s.usage)
		}
	}
}

// Each Claude model gets the thinking settings it accepts.
func TestAnthropicThinkingByModel(t *testing.T) {
	const (
		budget   = `"thinking":{"type":"enabled","budget_tokens":24576}`
		adaptive = `"thinking":{"type":"adaptive","display":"summarized"}`
		off      = `"thinking":{"type":"disabled"}`
	)
	cases := []struct{ model, effort, want, not string }{
		{"claude-3-7-sonnet-20250219", "high", budget, "output_config"},
		{"claude-opus-4-20250514", "high", budget, "output_config"},
		{"claude-haiku-4-5", "xhigh", budget, "output_config"},
		{"us.anthropic.claude-sonnet-4-5-20250929-v1:0", "high", budget, "output_config"},
		{"anthropic/claude-opus-4.5", "max", budget + `,"output_config":{"effort":"high"}`, "adaptive"},
		{"glm-5", "high", budget, "output_config"},
		{"claude-sonnet-4-6", "xhigh", adaptive + `,"output_config":{"effort":"high"}`, "budget"},
		{"claude-opus-4-6@20260205", "max", adaptive + `,"output_config":{"effort":"max"}`, "budget"},
		{"claude-mythos-preview", "xhigh", `"effort":"high"`, "budget"},
		{"claude-opus-4-7", "xhigh", adaptive + `,"output_config":{"effort":"xhigh"}`, "budget"},
		{"claude-opus-5-6", "minimal", adaptive + `,"output_config":{"effort":"low"}`, "budget"},
		{"claude-opus-5-6", "strange", adaptive, "output_config"},
		{"claude-newthing-7", "medium", adaptive + `,"output_config":{"effort":"medium"}`, "budget"},
		{"claude-newthing", "max", adaptive + `,"output_config":{"effort":"max"}`, "budget"},
		{"claude-haiku-4-5", "none", off, "output_config"},
		{"claude-opus-4-8", "none", off, "output_config"},
		{"claude-sonnet-5", "none", off, "output_config"},
		{"claude-haiku-5-5", "none", off, "output_config"},
		{"claude-opus-5-6", "none", `"output_config":{"effort":"low"}`, `"thinking"`},
		{"claude-fable-5", "none", `"output_config":{"effort":"low"}`, `"thinking"`},
		{"claude-newthing-7", "none", `"output_config":{"effort":"low"}`, `"thinking"`},
	}
	for _, c := range cases {
		out, lost := request(t, `{"model":"`+c.model+`","temperature":0.5,"max_tokens":32768,"reasoning_effort":"`+c.effort+`","messages":[{"role":"user","content":"x"}]}`, openai.Dialect, anthropic.Dialect)
		contains(t, out, c.want)
		lacks(t, out, c.not)
		if always := c.effort == "none" && c.want != off; always != slices.Contains(lost, "disabled thinking") {
			t.Errorf("%s %s lost %q", c.model, c.effort, lost)
		}
		if strings.Contains(out, `"temperature"`) != (c.model == "claude-haiku-4-5" && c.want == off) {
			t.Errorf("%s %s: temperature in %s", c.model, c.effort, out)
		}
	}
	// The output limit makes room for thinking unless the client chose it.
	out, _ := request(t, `{"model":"claude-opus-5-6","reasoning_effort":"high","messages":[]}`, openai.Dialect, anthropic.Dialect)
	contains(t, out, `"max_tokens":32768`)
	out, _ = request(t, `{"model":"claude-opus-5-6","reasoning_effort":"high","max_tokens":500,"messages":[]}`, openai.Dialect, anthropic.Dialect)
	contains(t, out, `"max_tokens":500`)
	// A budget becomes an effort where there is no budget.
	out, _ = request(t, `{"contents":[],"generationConfig":{"thinkingConfig":{"thinkingBudget":2000}}}`, gemini.Dialect, anthropic.Dialect)
	contains(t, out, `"budget_tokens":2000`)
	b, err := loom.EncodeRequest(&loom.Request{Model: "claude-opus-5-6", Reasoning: &loom.Reasoning{BudgetTokens: 2000}}, anthropic.Dialect, loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	contains(t, string(b), `"effort":"low"`)
	// Turned off with a high effort, which the API rejects together.
	b, _ = loom.EncodeRequest(&loom.Request{Model: "claude-opus-5", Reasoning: &loom.Reasoning{Disabled: true, Effort: "max"}}, anthropic.Dialect, loom.Options{})
	contains(t, string(b), `"effort":"high"`, `"disabled"`)
	for _, model := range []string{"claude-opus-5-6", "claude-haiku-4-5"} {
		r := &loom.Request{Model: model, Temperature: new(0.5), Reasoning: &loom.Reasoning{Effort: "low"}}
		if _, err := loom.EncodeRequest(r, anthropic.Dialect, loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
			t.Errorf("%s strict sampling: %v", model, err)
		}
	}
	r := &loom.Request{Model: "claude-opus-5-6", Reasoning: &loom.Reasoning{Disabled: true}}
	if _, err := loom.EncodeRequest(r, anthropic.Dialect, loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
		t.Errorf("strict disabled thinking: %v", err)
	}
}

// Settings that a Claude model answers with status 400 are left out and
// reported; the others go through.
func TestAnthropicRefusedSettings(t *testing.T) {
	const (
		tools = `,"tools":[{"type":"function","function":{"name":"f"}}],"parallel_tool_calls":false`
		named = tools + `,"tool_choice":{"type":"function","function":{"name":"f"}}`
		auto  = `"tool_choice":{"type":"auto","disable_parallel_tool_use":true}`
		tool  = `"tool_choice":{"type":"tool","name":"f","disable_parallel_tool_use":true}`
	)
	for _, c := range []struct{ model, members, want, not, lost string }{
		{"claude-opus-5-6", `,"temperature":0.2,"top_p":0.9`, "", `"t`, "sampling"},
		{"claude-opus-4-7", `,"top_p":0.9`, "", `"top_p"`, "sampling"},
		{"us.anthropic.claude-haiku-5-5", `,"temperature":0`, "", `"temperature"`, "sampling"},
		{"claude-sonnet-5", `,"temperature":1,"top_p":1`, "", `"t`, ""},
		{"claude-sonnet-4-6", `,"temperature":0.2,"top_p":0.9`, `"temperature":0.2`, `"top_p"`, "top_p with temperature"},
		{"claude-haiku-4-5", `,"temperature":1,"top_p":0.9`, `"top_p":0.9`, `"temperature"`, ""},
		{"claude-3-7-sonnet-20250219", `,"temperature":0.2,"top_p":0.9`, `"temperature":0.2,"top_p":0.9`, "x-", ""},
		{"glm-5", `,"temperature":0.2,"top_p":0.9`, `"temperature":0.2,"top_p":0.9`, "x-", ""},
		{"claude-opus-5-5", named, auto, `"name":"f","dis`, "forced tool"},
		{"claude-sonnet-5-6", tools + `,"tool_choice":"required"`, auto, `"any"`, "forced tool"},
		{"claude-fable-5-1", named, auto, `"type":"tool"`, "forced tool"},
		{"claude-newthing-7", named, auto, `"type":"tool"`, "forced tool"},
		{"claude-opus-5-6", tools + `,"tool_choice":"none"`, `"tool_choice":{"type":"none"}`, "x-", ""},
		{"claude-fable-5", named, tool, "x-", ""},
		{"claude-opus-5", named + `,"reasoning_effort":"high"`, tool, "x-", ""},
		{"claude-haiku-5-5", named, tool, "x-", ""},
		{"claude-haiku-4-5", named + `,"reasoning_effort":"high"`, tool, `"thinking"`, "thinking with forced tool"},
		{"glm-5", named + `,"reasoning_effort":"high"`, tool, "x-", ""},
	} {
		body := `{"model":"` + c.model + `","max_tokens":32768,"messages":[{"role":"user","content":"x"}]` + c.members + `}`
		out, lost := request(t, body, openai.Dialect, anthropic.Dialect)
		contains(t, out, c.want)
		if c.not == `"t` {
			lacks(t, out, `"temperature"`)
			lacks(t, out, `"top_p"`)
		} else {
			lacks(t, out, c.not)
		}
		if got := strings.Join(lost, ","); got != c.lost {
			t.Errorf("%s%s lost %q, want %q", c.model, c.members, got, c.lost)
		}
		if c.lost != "" {
			r, err := openai.Dialect.DecodeRequest([]byte(body))
			if err != nil {
				t.Fatal(err)
			}
			if _, err := loom.EncodeRequest(r, anthropic.Dialect, loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
				t.Errorf("%s%s strict: %v", c.model, c.members, err)
			}
		}
	}
	out, lost := request(t, `{"model":"claude-opus-5-6","input":"x","tools":[{"type":"web_search"}],"tool_choice":{"type":"web_search"}}`, responses.Dialect, anthropic.Dialect)
	lacks(t, out, `"tool_choice"`)
	if !slices.Equal(lost, []string{"forced web search"}) {
		t.Errorf("search lost %q", lost)
	}
	for model, want := range map[string]bool{"claude-opus-5-6": false, "claude-opus-5": true, "claude-mythos-preview": true, "claude-haiku-6": false, "glm-5": true} {
		if anthropic.AcceptsForcedTool(model) != want {
			t.Errorf("AcceptsForcedTool(%q) = %v", model, !want)
		}
	}
}

// OpenAI's 12-hour cache writes cost twice its 30-minute ones.
func TestResponsesCacheWriteLifetimes(t *testing.T) {
	u, err := responses.Dialect.ResponseUsage([]byte(`{"status":"completed","output":[],"usage":{"input_tokens":12000,"input_tokens_details":{"cached_tokens":4000,"cache_write_tokens":7000,"cache_write_tokens_details":{"ttl_30m_tokens":3000,"ttl_12h_tokens":4000}},"output_tokens":5}}`))
	if want := (loom.Usage{Input: 1000, CacheRead: 4000, CacheWrite5m: 3000, CacheWrite1h: 4000, Output: 5}); err != nil || u != want {
		t.Errorf("usage %+v, %v", u, err)
	}
}

func TestAnthropicOutputConfig(t *testing.T) {
	const schema = `{"type":"json_schema","schema":{"type":"object"}}`
	out, _ := request(t, `{"model":"claude-opus-5-6","messages":[],"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"object"}}}}`, openai.Dialect, anthropic.Dialect)
	contains(t, out, `"output_config":{"format":`+schema+`}`)
	lacks(t, out, `"output_format"`)

	body := `{"model":"claude-opus-5-6","max_tokens":99,"thinking":{"type":"adaptive"},"output_config":{"effort":"xhigh","format":` + schema + `,"task_budget":{"total":5}},"messages":[]}`
	out, lost := request(t, body, anthropic.Dialect, openai.Dialect)
	contains(t, out, `"reasoning_effort":"high"`, `"json_schema":{"name":"response","schema":{"type":"object"}}`)
	if !slices.Equal(lost, []string{"anthropic output_config"}) {
		t.Errorf("lost %q", lost)
	}
	r, err := anthropic.Dialect.DecodeRequest([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	b, err := anthropic.Dialect.EncodeRequest(r, nil)
	if err != nil {
		t.Fatal(err)
	}
	contains(t, string(b), `"effort":"xhigh"`, schema, `"task_budget":{"total":5}`)
	out, lost = request(t, `{"model":"m","max_tokens":9,"output_config":{"effort":"low"},"messages":[]}`, anthropic.Dialect, responses.Dialect)
	contains(t, out, `"effort":"low"`)
	if len(lost) > 0 {
		t.Errorf("lost %q", lost)
	}
}

// A failure in a body with a success status is an error, with its usage.
func TestFailureInResponseBody(t *testing.T) {
	cases := []struct {
		d     loom.Dialect
		body  string
		kind  loom.ErrorKind
		msg   string
		input int64
	}{
		{responses.Dialect, `{"id":"r","status":"failed","error":{"code":"rate_limit_exceeded","message":"slow"},"output":[],"usage":{"input_tokens":7}}`, loom.ErrorRateLimit, "slow", 7},
		{responses.Dialect, `{"id":"r","status":"failed","error":null,"output":[]}`, loom.ErrorServer, "response failed", 0},
		{responses.Dialect, `{"error":{"code":429,"message":"slow"}}`, loom.ErrorRateLimit, "slow", 0},
		{openai.Compat, `{"error":{"code":503,"message":"provider down"},"usage":{"prompt_tokens":7}}`, loom.ErrorOverloaded, "provider down", 7},
		{openai.Compat, `{"error":{"code":"insufficient_quota","message":"no money"},"choices":[ ]}`, loom.ErrorRateLimit, "no money", 0},
		{openai.Compat, `{"error":"down"}`, loom.ErrorServer, `{"error":"down"}`, 0},
		{anthropic.Dialect, `{"type":"error","error":{"type":"overloaded_error","message":"busy"}}`, loom.ErrorOverloaded, "busy", 0},
		{gemini.Dialect, `{"error":{"code":429,"message":"quota","status":"RESOURCE_EXHAUSTED"},"usageMetadata":{"promptTokenCount":7}}`, loom.ErrorRateLimit, "quota", 7},
	}
	for _, c := range cases {
		for _, to := range dialects {
			var sum loom.Summary
			out, u, err := loom.TranslateResponse([]byte(c.body), c.d, to, loom.Options{Summary: &sum})
			e, ok := errors.AsType[*loom.Error](err)
			if !ok || e.Kind != c.kind || e.Message != c.msg || u.Input != c.input || sum.Usage != u {
				t.Errorf("%s to %s: %#v usage %+v summary %+v", c.body, to.Name(), err, u, sum)
			}
			if same := loom.Same(c.d, to); same != (string(out) == c.body) {
				t.Errorf("%s to %s: body %s", c.body, to.Name(), out)
			}
		}
	}
	for d, body := range map[loom.Dialect]string{
		openai.Compat:     `{"error":{"code":0,"message":""},"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}]}`,
		openai.Dialect:    `{"error":"","choices":[]}`,
		responses.Dialect: `{"status":"completed","error":null,"output":[]}`,
		gemini.Dialect:    `{"promptFeedback":{"blockReason":"SAFETY"}}`,
		anthropic.Dialect: `{"type":"message","content":[]}`,
	} {
		if _, _, err := loom.TranslateResponse([]byte(body), d, d, loom.Options{}); err != nil {
			t.Errorf("%s: %v", body, err)
		}
		if _, err := d.DecodeResponse([]byte(body)); err != nil {
			t.Errorf("%s: %v", body, err)
		}
	}
}

func TestAnthropicDocumentSettings(t *testing.T) {
	out, _ := request(t, `{"model":"m","max_tokens":9,"messages":[{"role":"user","content":[
		{"type":"document","source":{"type":"text","media_type":"text/plain","data":"the doc"},"citations":{"enabled":true}},
		{"type":"search_result","source":"https://x.org/a","title":"A title","content":[{"type":"text","text":"the body"}],"citations":{"enabled":true}}]}]}`, anthropic.Dialect, openai.Compat)
	contains(t, out, `"the doc"`, `"A title\nhttps://x.org/a\nthe body"`)
	_, lost := request(t, `{"model":"m","max_tokens":9,"messages":[{"role":"user","content":[{"type":"container_upload","file_id":"f"}]}]}`, anthropic.Dialect, openai.Compat)
	if !slices.Equal(lost, []string{"anthropic unsupported container_upload"}) {
		t.Errorf("lost %q", lost)
	}
}

// joined reads the tool calls of a stream as name(id)args.
func joined(t *testing.T, in string, from loom.Dialect) (string, *loom.Response) {
	t.Helper()
	r, err := loom.CollectStream(strings.NewReader(in), from)
	if err != nil {
		t.Fatalf("%v in %s", err, in)
	}
	var got []string
	for _, p := range r.Parts {
		if p.Kind == loom.PartToolCall {
			got = append(got, p.ToolCall.Name+"("+p.ToolCall.ID+")"+string(p.ToolCall.Args))
		} else {
			got = append(got, p.Text)
		}
	}
	return strings.Join(got, " "), r
}

func TestChatToolCallStreams(t *testing.T) {
	delta := func(index, id, name, args string) string {
		s := `{"choices":[{"index":0,"delta":{"tool_calls":[{`
		if index != "" {
			s += `"index":` + index + `,`
		}
		if id != "" {
			s += `"id":"` + id + `",`
		}
		return s + `"function":{"name":"` + name + `","arguments":"` + args + `"}}]}}]}`
	}
	text := `{"choices":[{"index":0,"delta":{"content":"hm"}}]}`
	finish := `{"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`
	cases := map[string]struct {
		events []string
		want   string
	}{
		"in order":          {[]string{delta("0", "a", "f", ""), delta("0", "", "", "{}"), delta("1", "b", "g", "{"), delta("1", "", "", "}")}, "f(a){} g(b){}"},
		"one index":         {[]string{delta("0", "a", "f", "{}"), delta("0", "b", "g", "{}")}, "f(a){} g(b){}"},
		"interleaved":       {[]string{delta("0", "a", "f", "{"), delta("1", "b", "g", "{"), delta("0", "", "", "}"), delta("1", "", "", "}")}, "f(a){} g(b){}"},
		"opened together":   {[]string{delta("0", "a", "f", ""), delta("1", "", "", ""), delta("1", "b", "g", "{}"), delta("0", "", "", "{} ")}, "f(a){}  g(b){}"},
		"repeated ID":       {[]string{delta("", "a", "f", "{"), delta("", "a", "f", "}"), delta("", "b", "g", "{}")}, "f(a){} g(b){}"},
		"new ID each delta": {[]string{delta("0", "a", "f", "{"), delta("0", "z", "", "}")}, "f(a){}"},
		"names only":        {[]string{delta("", "", "f", "{}"), delta("", "", "g", "{}")}, "f(){} g(){}"},
		"text between":      {[]string{delta("0", "", "f", "{}"), text, delta("0", "", "g", "{}")}, "f(){} hm g(){}"},
	}
	for name, c := range cases {
		if got, _ := joined(t, frames(append(c.events, finish)...), openai.Compat); got != c.want {
			t.Errorf("%s: %s, want %s", name, got, c.want)
		}
	}
	// The arguments of calls in order are not held back.
	var b bytes.Buffer
	enc, dec := anthropic.Dialect.NewStreamEncoder(&b, &loom.Options{}), openai.Compat.NewStreamDecoder()
	for _, e := range []string{delta("0", "a", "f", "{}"), delta("1", "b", "g", `{\"k\":`)} {
		if err := dec.Decode(sseEvent(e), enc.Encode); err != nil {
			t.Fatal(err)
		}
	}
	contains(t, b.String(), `"partial_json":"{\"k\":"`)
	// A write error stops the decoder at every event.
	in := frames(delta("0", "a", "f", "{}"), delta("1", "b", "g", "{}"), finish)
	for n := range 6 {
		gone, dec := errors.New("gone"), openai.Compat.NewStreamDecoder()
		seen, err := 0, error(nil)
		for e := range strings.SplitSeq(strings.TrimSpace(in), "\n\n") {
			if err == nil {
				err = dec.Decode(sseEvent(strings.TrimPrefix(e, "data: ")), func(loom.Event) error {
					if seen++; seen > n {
						return gone
					}
					return nil
				})
			}
		}
		if !errors.Is(err, gone) {
			t.Errorf("after %d events: %v", n, err)
		}
	}
}

// A turn with tool calls stops for them, whatever the provider says.
func TestStopForToolCalls(t *testing.T) {
	const call = `"tool_calls":[{"index":0,"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]`
	out, _, err := loom.TranslateResponse([]byte(`{"choices":[{"message":{`+call+`},"finish_reason":"stop"}]}`), openai.Dialect, anthropic.Dialect, loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	contains(t, string(out), `"stop_reason":"tool_use"`)
	for _, last := range []string{`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`, `[DONE]`} {
		s := stream(frames(`{"choices":[{"index":0,"delta":{`+call+`}}]}`, last), openai.Dialect, anthropic.Dialect)
		contains(t, s.out, `"stop_reason":"tool_use"`)
	}
	// The last event of a Responses stream may leave the output out.
	end := `{"type":"response.completed","response":{"id":"r","status":"completed","output":[],"usage":{"input_tokens":1}}}`
	s := stream(frames(`{"type":"response.output_item.done","output_index":0,"item":{"type":"web_search_call","id":"w"}}`,
		`{"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}}`, end), responses.Dialect, anthropic.Dialect)
	if s.sum.Stop != loom.StopToolUse || s.usage.WebSearches != 1 {
		t.Errorf("stop %v usage %+v", s.sum.Stop, s.usage)
	}
	s = stream(frames(`{"type":"response.refusal.delta","delta":"no"}`, end), responses.Dialect, anthropic.Dialect)
	if s.sum.Stop != loom.StopRefusal {
		t.Errorf("refusal stop %v", s.sum.Stop)
	}
}

func TestGeminiSchemaAndLevel(t *testing.T) {
	body := `{"contents":[],"generationConfig":{"responseSchema":{"type":"ARRAY","items":{"type":"STRING"},"minItems":"2"},"thinkingConfig":{"thinkingLevel":"HIGH"}},"tools":[{"functionDeclarations":[
		{"name":"f","parameters":{"type":"OBJECT","properties":{"type":{"type":"STRING","nullable":true},"b":{"anyOf":[{"type":"INTEGER"},{"type":"TYPE_UNSPECIFIED"}]}},"required":["type"]}},
		{"name":"g","parametersJsonSchema":{"type":"object","enum":["OBJECT"]}},{"name":"h","parameters":true}]}]}`
	out, _ := request(t, body, gemini.Dialect, openai.Compat)
	contains(t, out, `"reasoning_effort":"high"`,
		`{"type":"object","properties":{"type":{"type":["string","null"]},"b":{"anyOf":[{"type":"integer"},{}]}},"required":["type"]}`,
		`{"type":"object","enum":["OBJECT"]}`, `"parameters":true`, `{"type":"array","items":{"type":"string"},"minItems":2}`)
	r, err := gemini.Dialect.DecodeRequest([]byte(`{"contents":[],"generationConfig":{"thinkingConfig":{"thinkingLevel":"THINKING_LEVEL_UNSPECIFIED"}}}`))
	if err != nil || r.Reasoning.Effort != "" {
		t.Errorf("%+v %v", r.Reasoning, err)
	}
}

func TestResponsesCustomToolHistory(t *testing.T) {
	body := `{"model":"m","input":[{"role":"user","content":"x"},{"type":"custom_tool_call","call_id":"c","name":"apply_patch","input":"*** Begin"},{"type":"custom_tool_call_output","call_id":"c","output":"done"}]}`
	for _, to := range []loom.Dialect{openai.Compat, anthropic.Dialect, gemini.Dialect} {
		out, lost := request(t, body, responses.Dialect, to)
		contains(t, out, "apply_patch", "*** Begin", "done")
		if len(lost) > 0 {
			t.Errorf("%s lost %q", to.Name(), lost)
		}
	}
}

func TestAudioInput(t *testing.T) {
	const body = `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hear"},{"type":"input_audio","input_audio":{"data":"UklG","format":"wav"}}]}]}`
	out, lost := request(t, body, openai.Compat, gemini.Dialect)
	contains(t, out, `"inlineData":{"mimeType":"audio/wav","data":"UklG"}`)
	if len(lost) > 0 {
		t.Errorf("lost %q", lost)
	}
	for _, to := range []loom.Dialect{anthropic.Dialect, responses.Dialect} {
		out, lost := request(t, body, openai.Compat, to)
		lacks(t, out, "UklG")
		if !slices.Equal(lost, []string{"audio input"}) {
			t.Errorf("%s lost %q", to.Name(), lost)
		}
		if _, err := loom.TranslateRequest([]byte(body), openai.Compat, to, loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
			t.Errorf("%s strict: %v", to.Name(), err)
		}
	}
	audio := func(mime string) string {
		return `{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"` + mime + `","data":"UklG"}}]}]}`
	}
	out, _ = request(t, audio("audio/mpeg"), gemini.Dialect, openai.Compat)
	contains(t, out, `"input_audio":{"data":"UklG","format":"mp3"}`)
	if _, lost := request(t, audio("audio/ogg"), gemini.Dialect, openai.Compat); !slices.Equal(lost, []string{"audio input"}) {
		t.Errorf("lost %q", lost)
	}
	if _, err := loom.TranslateRequest([]byte(audio("audio/ogg")), gemini.Dialect, openai.Compat, loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
		t.Errorf("strict: %v", err)
	}
	_, lost = request(t, `{"model":"m","messages":[{"role":"function","name":"f","content":"x"},{"role":"user","content":[{"type":"video_url"}]}]}`, openai.Compat, gemini.Dialect)
	if !slices.Equal(lost, []string{"openai unsupported function message", "openai unsupported video_url"}) {
		t.Errorf("lost %q", lost)
	}
	// The markers of lost content never reach a body of the same dialect.
	for d, body := range map[loom.Dialect]string{
		openai.Compat:     `{"model":"m","seed":1,"messages":[{"role":"user","content":[{"type":"video_url"}]}]}`,
		responses.Dialect: `{"model":"m","seed":1,"input":[{"type":"compaction"}]}`,
		anthropic.Dialect: `{"model":"m","seed":1,"messages":[{"role":"user","content":[{"type":"mystery"}]}]}`,
	} {
		r, err := d.DecodeRequest([]byte(body))
		if err != nil {
			t.Fatal(err)
		}
		var lost []string
		b, err := d.EncodeRequest(r, &loom.Options{Loss: func(f string) error { lost = append(lost, f); return nil }})
		if err != nil || len(lost) != 1 {
			t.Errorf("%s: %v, lost %q", d.Name(), err, lost)
		}
		contains(t, string(b), `"seed":1`)
		lacks(t, string(b), "unsupported")
	}
}

func TestGeneratedImages(t *testing.T) {
	const candidate = `{"candidates":[{"content":{"parts":[{"text":"here"},{"inlineData":{"mimeType":"image/png","data":"iVBO"},"thoughtSignature":"sig"},{"fileData":{"mimeType":"application/pdf","fileUri":"gs://f"}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1290}}`
	check := func(to loom.Dialect, kind, out string, lost []string) {
		t.Helper()
		want := []string{"assistant image", "assistant file"}
		if to.Name() == "responses" {
			want = want[1:]
			contains(t, out, `"type":"image_generation_call"`, `"result":"iVBO"`, `"output_format":"png"`)
		}
		if !slices.Equal(lost, want) {
			t.Errorf("%s %s lost %q, want %q", to.Name(), kind, lost, want)
		}
	}
	for _, to := range []loom.Dialect{openai.Dialect, anthropic.Dialect, responses.Dialect} {
		s := stream(frames(candidate), gemini.Dialect, to)
		if s.err != nil {
			t.Fatal(s.err)
		}
		check(to, "stream", s.out, s.lost)
		var lost []string
		out, _, err := loom.TranslateResponse([]byte(candidate), gemini.Dialect, to, loom.Options{Loss: func(f string) error { lost = append(lost, f); return nil }})
		if err != nil {
			t.Fatal(err)
		}
		check(to, "response", string(out), lost)
		if _, _, err := loom.TranslateResponse([]byte(candidate), gemini.Dialect, to, loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
			t.Errorf("%s strict: %v", to.Name(), err)
		}
	}
	// A history may hold an image whose content was not kept.
	bare := &loom.Request{Model: "m", Messages: []loom.Message{{Role: loom.RoleAssistant, Parts: []loom.Part{{Kind: loom.PartImage}, loom.Text("x")}}}}
	for _, to := range dialects {
		if _, err := loom.EncodeRequest(bare, to, loom.Options{}); err != nil {
			t.Errorf("%s: %v", to.Name(), err)
		}
	}
	// Collected and replayed, the answer keeps its media.
	r, err := loom.CollectStream(strings.NewReader(frames(candidate)), gemini.Dialect)
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := loom.StreamResponse(&b, r, gemini.Dialect, loom.Options{}); err != nil {
		t.Fatal(err)
	}
	contains(t, b.String(), `"thoughtSignature":"sig","inlineData":{"mimeType":"image/png","data":"iVBO"}`, `"fileUri":"gs://f"`)
	out, err := gemini.Dialect.EncodeResponse(r, nil)
	if err != nil {
		t.Fatal(err)
	}
	contains(t, string(out), `"data":"iVBO"`, `"fileUri":"gs://f"`)
}

// One event may carry a whole image, larger than the SSE reader's default.
func TestLargeEvent(t *testing.T) {
	image := base64.StdEncoding.EncodeToString(make([]byte, 7<<20))
	in := frames(`{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"` + image + `"}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1290}}`)
	if s := stream(in, gemini.Dialect, gemini.Dialect); s.err != nil || s.usage.Output != 1290 || len(s.out) != len(in) {
		t.Errorf("%d bytes, usage %+v: %v", len(s.out), s.usage, s.err)
	}
	if _, err := loom.CollectStream(strings.NewReader(in), gemini.Dialect); err != nil {
		t.Error(err)
	}
}

func TestResponsesNestedStreamError(t *testing.T) {
	s := stream(frames(`{"type":"error","error":{"type":"insufficient_quota","code":"insufficient_quota","message":"quota gone"},"sequence_number":2}`), responses.Dialect, openai.Dialect)
	e, ok := errors.AsType[*loom.Error](s.err)
	if !ok || e.Kind != loom.ErrorRateLimit || e.Message != "quota gone" {
		t.Errorf("%#v", s.err)
	}
	contains(t, s.out, "quota gone")
}

// A call the token limit cut must not reach a Gemini client as a whole one.
func TestGeminiTruncatedCall(t *testing.T) {
	s := stream(frames(`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"rm","arguments":"{\"path\":\"/x"}}]}}]}`,
		`{"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}`), openai.Compat, gemini.Dialect)
	lacks(t, s.out, "functionCall")
	contains(t, s.out, "MAX_TOKENS")
	if !slices.Equal(s.lost, []string{"truncated tool call"}) {
		t.Errorf("lost %q", s.lost)
	}
	body := []byte(`{"choices":[{"message":{"tool_calls":[{"id":"a","function":{"name":"rm","arguments":"{\"path\":\"/x"}},{"id":"b","function":{"name":"ls","arguments":""}}]},"finish_reason":"length"}]}`)
	out, _, err := loom.TranslateResponse(body, openai.Compat, gemini.Dialect, loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	lacks(t, string(out), `"rm"`)
	contains(t, string(out), `"name":"ls","args":{}`)
	if _, _, err := loom.TranslateResponse(body, openai.Compat, gemini.Dialect, loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
		t.Errorf("strict: %v", err)
	}
}

func TestEffortAboveHigh(t *testing.T) {
	for _, effort := range []string{"high", "xhigh", "max"} {
		out, _ := request(t, `{"model":"m","reasoning_effort":"`+effort+`","messages":[]}`, openai.Dialect, gemini.Dialect)
		contains(t, out, `"thinkingBudget":24576`)
	}
}
