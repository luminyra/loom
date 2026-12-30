package loom_test

import (
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
	"github.com/luminyra/trans/sse"
)

// usageOf reads the usage of a body both ways, which must agree.
func usageOf(t *testing.T, d loom.Dialect, body string) loom.Usage {
	t.Helper()
	u, err := d.ResponseUsage([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	r, err := d.DecodeResponse([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	if r.Usage != u {
		t.Errorf("DecodeResponse %+v, ResponseUsage %+v", r.Usage, u)
	}
	return u
}

// Usage names what a provider bills apart from tokens, and the tier that
// sets the price.
func TestUsageOfWhatIsBilledApart(t *testing.T) {
	for name, c := range map[string]struct {
		d    loom.Dialect
		body string
		want loom.Usage
	}{
		"hosted tools": {responses.Dialect, `{"status":"completed","service_tier":"priority","output":[{"type":"image_generation_call","result":"eA=="},{"type":"code_interpreter_call"},{"type":"file_search_call"},{"type":"web_search_call"},{"type":"mcp_call"},{"type":"custom_tool_call","input":"x"}],"usage":{"input_tokens":5,"output_tokens":2}}`,
			loom.Usage{Input: 5, Output: 2, WebSearches: 1, OtherCalls: 3, ServiceTier: "priority"}},
		"other models": {anthropic.Dialect, `{"content":[{"type":"text","text":"a"}],"usage":{"input_tokens":10,"output_tokens":2,"speed":"fast","iterations":[{"type":"compaction","input_tokens":100,"cache_read_input_tokens":7,"output_tokens":30},{"type":"message","input_tokens":10,"output_tokens":2},{"type":"advisor_message","model":"m","input_tokens":9,"output_tokens":9}]}}`,
			loom.Usage{Input: 110, CacheRead: 7, Output: 32, OtherCalls: 1, ServiceTier: "fast"}},
		"code execution": {anthropic.Dialect, `{"content":[{"type":"text","text":"a"}],"usage":{"input_tokens":1,"output_tokens":1,"speed":"standard","server_tool_use":{"code_execution_requests":2}}}`,
			loom.Usage{Input: 1, Output: 1, OtherCalls: 2, ServiceTier: "standard"}},
		"code execution of a search": {anthropic.Dialect, `{"content":[{"type":"text","text":"a"}],"usage":{"input_tokens":1,"output_tokens":1,"server_tool_use":{"web_search_requests":1,"code_execution_requests":2}}}`,
			loom.Usage{Input: 1, Output: 1, WebSearches: 1}},
		"grounding": {gemini.Dialect, `{"candidates":[{"content":{"parts":[{"text":"a"}]},"groundingMetadata":{"webSearchQueries":["a","b"],"groundingChunks":[{"web":{"uri":"u"}},{"maps":{"uri":"u"}}]}}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":1,"serviceTier":"priority"}}`,
			loom.Usage{Input: 3, Output: 1, WebSearches: 2, OtherCalls: 1, ServiceTier: "priority"}},
		"grounding without queries": {gemini.Dialect, `{"candidates":[{"groundingMetadata":{"groundingChunks":[{"web":{"uri":"u"}},{"web":{"uri":"v"}}]}}],"usageMetadata":{"promptTokenCount":3}}`,
			loom.Usage{Input: 3, WebSearches: 1}},
		"chat citations": {openai.Dialect, `{"service_tier":"default","choices":[{"message":{"content":"a","annotations":[{"type":"url_citation","url_citation":{"url":"u"}}]}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`,
			loom.Usage{Input: 3, Output: 1, WebSearches: 1, ServiceTier: "default"}},
		"chat search results": {openai.Compat, `{"choices":[{"message":{"content":"a"}}],"web_search":[{"link":"u"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`,
			loom.Usage{Input: 3, Output: 1, WebSearches: 1}},
		"chat search count": {openai.Compat, `{"choices":[{"message":{"content":"a"}}],"citations":["u"],"usage":{"prompt_tokens":3,"completion_tokens":1,"plugins":{"search":{"count":2}}}}`,
			loom.Usage{Input: 3, Output: 1, WebSearches: 2}},
		"chat search queries": {openai.Compat, `{"choices":[{"message":{"content":"a"}}],"usage":{"prompt_tokens":3,"completion_tokens":1,"num_search_queries":4}}`,
			loom.Usage{Input: 3, Output: 1, WebSearches: 4}},
		"chat builtin search": {openai.Compat, `{"choices":[{"message":{"tool_calls":[{"id":"1","type":"builtin_function","function":{"name":"$web_search","arguments":"{}"}}]}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`,
			loom.Usage{Input: 3, Output: 1, WebSearches: 1}},
	} {
		t.Run(name, func(t *testing.T) {
			if u := usageOf(t, c.d, c.body); u != c.want {
				t.Errorf("got  %+v\nwant %+v", u, c.want)
			}
		})
	}
	if (loom.Usage{ServiceTier: "default"}).IsZero() != true {
		t.Error("a tier alone is no usage")
	}
}

func TestStreamedUsageOfWhatIsBilledApart(t *testing.T) {
	for name, c := range map[string]struct {
		d    loom.Dialect
		in   string
		want loom.Usage
	}{
		"hosted tools": {responses.Dialect, frames(`{"type":"response.created","response":{"id":"r"}}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"image_generation_call","result":"eA=="}}`,
			`{"type":"response.completed","response":{"id":"r","status":"completed","service_tier":"priority","output":[],"usage":{"input_tokens":5,"output_tokens":2}}}`),
			loom.Usage{Input: 5, Output: 2, OtherCalls: 1, ServiceTier: "priority"}},
		"iterations": {anthropic.Dialect, frames(`{"type":"message_start","message":{"id":"m","usage":{"input_tokens":10,"output_tokens":1,"speed":"fast"}}}`,
			`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4,"iterations":[{"type":"compaction","input_tokens":100,"output_tokens":30},{"type":"message","input_tokens":10,"output_tokens":4},{"type":"advisor_message","input_tokens":9,"output_tokens":9}]}}`,
			`{"type":"message_stop"}`),
			loom.Usage{Input: 110, Output: 34, OtherCalls: 1, ServiceTier: "fast"}},
		"grounding": {gemini.Dialect, frames(`{"candidates":[{"content":{"parts":[{"text":"a"}]},"groundingMetadata":{"webSearchQueries":["a"]}}]}`,
			`{"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":1}}`),
			loom.Usage{Input: 3, Output: 1, WebSearches: 1}},
		"chat": {openai.Dialect, frames(`{"id":"c","service_tier":"priority","choices":[{"index":0,"delta":{"content":"a","annotations":[{"type":"url_citation","url_citation":{"url":"u"}}]}}]}`,
			`{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`, `{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1}}`, `[DONE]`),
			loom.Usage{Input: 3, Output: 1, WebSearches: 1, ServiceTier: "priority"}},
	} {
		t.Run(name, func(t *testing.T) {
			if s := stream(c.in, c.d, c.d); s.err != nil || s.usage != c.want {
				t.Errorf("got  %+v, %v\nwant %+v", s.usage, s.err, c.want)
			}
		})
	}
}

// Output that no event or part carries is still counted, for the estimate of
// an answer that breaks off.
func TestUnseenOutput(t *testing.T) {
	for name, c := range map[string]struct {
		d      loom.Dialect
		events []string
		want   int
	}{
		"custom tool": {responses.Dialect, []string{`{"type":"response.custom_tool_call_input.delta","output_index":0,"delta":"hello"}`,
			`{"type":"response.custom_tool_call_input.delta","output_index":0,"delta":" you"}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"custom_tool_call","input":"hello you"}}`}, 9},
		"custom tool at once": {responses.Dialect, []string{`{"type":"response.output_item.done","output_index":0,"item":{"type":"custom_tool_call","input":"hello"}}`}, 5},
		"code":                {responses.Dialect, []string{`{"type":"response.code_interpreter_call_code.delta","delta":"print"}`}, 5},
		"choices": {openai.Dialect, []string{`{"choices":[{"index":0,"delta":{"content":"seen"}},{"index":1,"delta":{"content":"abc","reasoning_content":"de"}},{"index":2,"delta":{"tool_calls":[{"index":0,"function":{"name":"f","arguments":"{}"}}]}}]}`,
			`{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"type":"custom","custom":{"name":"c","input":"xyz"}}]}}]}`}, 10},
		"candidates": {gemini.Dialect, []string{`{"candidates":[{"content":{"parts":[{"text":"seen"}]}},{"index":1,"content":{"parts":[{"text":"abc"},{"functionCall":{"name":"f","args":{}}}]}}]}`}, 5},
		"server tool": {anthropic.Dialect, []string{`{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"s","name":"web_search","input":{}}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"q\":1}"}}`}, 7},
	} {
		t.Run(name, func(t *testing.T) {
			d := c.d.NewStreamDecoder()
			for _, e := range c.events {
				if err := d.Decode(sse.Event{Data: []byte(e)}, func(loom.Event) error { return nil }); err != nil {
					t.Fatal(err)
				}
			}
			if got := d.(loom.UnseenCounter).Unseen(); got != c.want {
				t.Errorf("%d bytes, want %d", got, c.want)
			}
		})
	}
	for body, d := range map[string]loom.Dialect{
		`{"choices":[{"message":{"content":"seen"}},{"index":1,"message":{"content":"abcde"}}]}`:                   openai.Dialect,
		`{"candidates":[{"content":{"parts":[{"text":"seen"}]}},{"content":{"parts":[{"text":"abcde"}]}}]}`:        gemini.Dialect,
		`{"status":"completed","output":[{"type":"custom_tool_call","call_id":"c","name":"out","input":"abcde"}]}`: responses.Dialect,
	} {
		r, err := d.DecodeResponse([]byte(body))
		if err != nil || r.Unseen != 5 {
			t.Errorf("%s: %+v, %v", d.Name(), r, err)
		}
	}
}

// Of several output limits Peek reports the largest, wherever it stands.
func TestPeekLargestLimit(t *testing.T) {
	for _, body := range []string{
		`{"max_tokens":64000,"max_output_tokens":1}`, `{"max_completion_tokens":1,"max_tokens":64000}`, `{"max_tokens":64000,"max_completion_tokens":1}`,
	} {
		if info, err := loom.Peek([]byte(body)); err != nil || info.MaxTokens != 64000 {
			t.Errorf("%s: %+v, %v", body, info, err)
		}
	}
}
