package loom_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"reflect"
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

func object(t *testing.T, b []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("%v: %s", err, b)
	}
	return m
}

func jsonOf(t *testing.T, v any) string {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// assemble decodes an event stream of d into a response.
func assemble(t *testing.T, d loom.Dialect, stream []byte) *loom.Response {
	t.Helper()
	r := &loom.Response{}
	pos := map[int]int{}
	emit := func(e loom.Event) error {
		switch e.Kind {
		case loom.EventStart:
			r.ID, r.Model = e.ID, e.Model
		case loom.EventPartStart:
			pos[e.Index] = len(r.Parts)
			p := loom.Part{Kind: e.Part, Search: e.Search}
			if e.Part == loom.PartToolCall {
				p.ToolCall = &loom.ToolCall{ID: e.ID, Name: e.Name}
			}
			r.Parts = append(r.Parts, p)
		case loom.EventText:
			r.Parts[pos[e.Index]].Text += e.Text
		case loom.EventCitation:
			p := &r.Parts[pos[e.Index]]
			p.Citations = append(p.Citations, *e.Citation)
		case loom.EventUsage:
			r.Usage = e.Usage
		case loom.EventStop:
			r.Stop = e.Stop
		case loom.EventError:
			return e.Err
		}
		return nil
	}
	dec := d.NewStreamDecoder()
	rd := sse.NewReader(bytes.NewReader(stream))
	for {
		e, err := rd.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		if err := dec.Decode(e, emit); err != nil {
			t.Fatalf("%s: %v\n%s", d.Name(), err, stream)
		}
	}
	if err := dec.Close(emit); err != nil {
		t.Fatalf("%s close: %v\n%s", d.Name(), err, stream)
	}
	return r
}

const responsesSearchRequest = `{"model":"m","input":"news?","tools":[{"type":"web_search_preview","filters":{"allowed_domains":["a.com"],"blocked_domains":["b.com"]},"user_location":{"type":"approximate","country":"CN","region":"Beijing","city":"Beijing","timezone":"Asia/Shanghai"},"search_context_size":"high"}],"tool_choice":"required","max_tool_calls":2,"store":false}`

func TestWebSearchRequestResponses(t *testing.T) {
	r, err := responses.Dialect.DecodeRequest([]byte(responsesSearchRequest))
	if err != nil {
		t.Fatal(err)
	}
	want := &loom.WebSearch{Required: true, MaxUses: 2, AllowedDomains: []string{"a.com"}, BlockedDomains: []string{"b.com"},
		Location: &loom.Location{Country: "CN", Region: "Beijing", City: "Beijing", Timezone: "Asia/Shanghai"}, ContextSize: "high"}
	if !reflect.DeepEqual(r.WebSearch, want) || r.ToolChoice != nil || len(r.Tools) != 0 {
		t.Fatalf("decoded %+v tools %+v choice %+v", r.WebSearch, r.Tools, r.ToolChoice)
	}
	if _, ok := r.Extra.Members["max_tool_calls"]; ok {
		t.Error("max_tool_calls left in extra")
	}
	out, err := responses.Dialect.EncodeRequest(r, &loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	m := object(t, out)
	tool := m["tools"].([]any)[0].(map[string]any)
	if tool["type"] != "web_search" || tool["search_context_size"] != "high" || jsonOf(t, tool["filters"]) != `{"allowed_domains":["a.com"],"blocked_domains":["b.com"]}` ||
		tool["user_location"].(map[string]any)["type"] != "approximate" {
		t.Errorf("tool %v", tool)
	}
	if m["tool_choice"] != "required" || m["max_tool_calls"] != 2.0 || !slices.Contains(m["include"].([]any), any("web_search_call.action.sources")) {
		t.Errorf("request %s", out)
	}

	// Anthropic: forced search tool.
	out, err = loom.TranslateRequest([]byte(responsesSearchRequest), responses.Dialect, anthropic.Dialect, loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	m = object(t, out)
	tool = m["tools"].([]any)[0].(map[string]any)
	if tool["type"] != "web_search_20250305" || tool["name"] != "web_search" || tool["max_uses"] != 2.0 ||
		jsonOf(t, tool["user_location"]) != `{"city":"Beijing","country":"CN","region":"Beijing","timezone":"Asia/Shanghai","type":"approximate"}` {
		t.Errorf("anthropic tool %v", tool)
	}
	if jsonOf(t, m["tool_choice"]) != `{"name":"web_search","type":"tool"}` {
		t.Errorf("anthropic choice %v", m["tool_choice"])
	}

	// Chat Completions: web_search_options, with losses reported.
	var lost []string
	out, err = loom.TranslateRequest([]byte(responsesSearchRequest), responses.Dialect, openai.Dialect, loom.Options{Loss: func(f string) error { lost = append(lost, f); return nil }})
	if err != nil {
		t.Fatal(err)
	}
	if jsonOf(t, object(t, out)["web_search_options"]) != `{"search_context_size":"high","user_location":{"approximate":{"city":"Beijing","country":"CN","region":"Beijing","timezone":"Asia/Shanghai"},"type":"approximate"}}` {
		t.Errorf("chat %s", out)
	}
	if !slices.Contains(lost, "web search domains") || !slices.Contains(lost, "web search max uses") {
		t.Errorf("losses %v", lost)
	}
	if _, err := loom.TranslateRequest([]byte(responsesSearchRequest), responses.Dialect, openai.Dialect, loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
		t.Errorf("strict: %v", err)
	}

	// Gemini: google_search.
	lost = nil
	out, err = loom.TranslateRequest([]byte(responsesSearchRequest), responses.Dialect, gemini.Dialect, loom.Options{Loss: func(f string) error { lost = append(lost, f); return nil }})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `{"google_search":{}}`) || !slices.Contains(lost, "web search options") {
		t.Errorf("gemini %s %v", out, lost)
	}
	if _, err := loom.TranslateRequest([]byte(responsesSearchRequest), responses.Dialect, gemini.Dialect, loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
		t.Errorf("gemini strict: %v", err)
	}

	// Same dialect: bytes pass through.
	out, err = loom.TranslateRequest([]byte(responsesSearchRequest), responses.Dialect, responses.Dialect, loom.Options{})
	if err != nil || string(out) != responsesSearchRequest {
		t.Errorf("passthrough changed: %s %v", out, err)
	}
}

func TestWebSearchRequestChoices(t *testing.T) {
	// A Responses search tool named by tool_choice beside a function.
	body := `{"model":"m","input":"q","tools":[{"type":"function","name":"f"},{"type":"web_search_2025_08_26"},{"type":"code_interpreter"}],"tool_choice":{"type":"web_search"}}`
	r, err := responses.Dialect.DecodeRequest([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	if r.WebSearch == nil || !r.WebSearch.Required || r.ToolChoice != nil || len(r.Tools) != 1 {
		t.Fatalf("%+v %+v", r.WebSearch, r.ToolChoice)
	}
	out, _ := responses.Dialect.EncodeRequest(r, &loom.Options{})
	m := object(t, out)
	if jsonOf(t, m["tool_choice"]) != `{"type":"web_search"}` || len(m["tools"].([]any)) != 3 {
		t.Errorf("%s", out)
	}
	// "required" with a function tool stays a tool choice.
	r, _ = responses.Dialect.DecodeRequest([]byte(`{"model":"m","input":"q","tools":[{"type":"function","name":"f"},{"type":"web_search"}],"tool_choice":"required"}`))
	if r.WebSearch.Required || r.ToolChoice == nil || r.ToolChoice.Mode != loom.ToolRequired {
		t.Errorf("required with functions: %+v %+v", r.WebSearch, r.ToolChoice)
	}

	// Anthropic: named and any.
	for _, choice := range []string{`{"type":"tool","name":"search"}`, `{"type":"any"}`} {
		body := `{"model":"m","max_tokens":10,"messages":[{"role":"user","content":"q"}],"tools":[{"type":"web_search_20260209","name":"search","max_uses":4,"allowed_domains":["x.org"],"user_location":{"type":"approximate","city":"Paris","country":"FR"}}],"tool_choice":` + choice + `}`
		r, err := anthropic.Dialect.DecodeRequest([]byte(body))
		if err != nil {
			t.Fatal(err)
		}
		want := &loom.WebSearch{Required: true, MaxUses: 4, AllowedDomains: []string{"x.org"}, Location: &loom.Location{City: "Paris", Country: "FR"}}
		if !reflect.DeepEqual(r.WebSearch, want) || r.ToolChoice != nil {
			t.Errorf("%s: %+v %+v", choice, r.WebSearch, r.ToolChoice)
		}
		out, err := loom.TranslateRequest([]byte(body), anthropic.Dialect, responses.Dialect, loom.Options{})
		if err != nil {
			t.Fatal(err)
		}
		m := object(t, out)
		if m["tool_choice"] != "required" || m["max_tool_calls"] != 4.0 {
			t.Errorf("to responses: %s", out)
		}
	}
	// Anthropic encoder: a forced search cannot go with thinking.
	r = &loom.Request{Model: "m", MaxTokens: 100, Reasoning: &loom.Reasoning{BudgetTokens: 2048}, WebSearch: &loom.WebSearch{Required: true},
		Messages: []loom.Message{{Role: loom.RoleUser, Parts: []loom.Part{loom.Text("q")}}}}
	if _, err := anthropic.Dialect.EncodeRequest(r, &loom.Options{Loss: loom.Strict}); !errors.Is(err, loom.ErrLossy) {
		t.Errorf("thinking: %v", err)
	}
	out, err = anthropic.Dialect.EncodeRequest(r, &loom.Options{})
	if err != nil || object(t, out)["tool_choice"] != nil {
		t.Errorf("thinking choice: %s %v", out, err)
	}
	// With parallel tool use off.
	r = &loom.Request{Model: "m", ParallelToolCalls: new(false), WebSearch: &loom.WebSearch{Required: true},
		Messages: []loom.Message{{Role: loom.RoleUser, Parts: []loom.Part{loom.Text("q")}}}}
	out, _ = anthropic.Dialect.EncodeRequest(r, &loom.Options{})
	if jsonOf(t, object(t, out)["tool_choice"]) != `{"disable_parallel_tool_use":true,"name":"web_search","type":"tool"}` {
		t.Errorf("parallel: %s", out)
	}

	// Chat Completions.
	body = `{"model":"m","messages":[{"role":"user","content":"q"}],"web_search_options":{"search_context_size":"low","user_location":{"type":"approximate","approximate":{"country":"GB","city":"London"}}}}`
	r, err = openai.Dialect.DecodeRequest([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(r.WebSearch, &loom.WebSearch{ContextSize: "low", Location: &loom.Location{Country: "GB", City: "London"}}) || len(r.Extra.Members) != 0 {
		t.Errorf("chat: %+v %v", r.WebSearch, r.Extra)
	}
	out, _ = loom.TranslateRequest([]byte(body), openai.Dialect, anthropic.Dialect, loom.Options{})
	if !strings.Contains(string(out), `"type":"web_search_20250305"`) || strings.Contains(string(out), "tool_choice") {
		t.Errorf("chat to anthropic: %s", out)
	}

	// Gemini.
	for _, key := range []string{"google_search", "googleSearch"} {
		r, err := gemini.Dialect.DecodeRequest([]byte(`{"contents":[{"role":"user","parts":[{"text":"q"}]}],"tools":[{"` + key + `":{},"codeExecution":{}}]}`))
		if err != nil {
			t.Fatal(err)
		}
		if r.WebSearch == nil || !strings.Contains(string(r.Extra.Members[" server tools"]), "codeExecution") || strings.Contains(string(r.Extra.Members[" server tools"]), "oogle") {
			t.Errorf("gemini %s: %+v %v", key, r.WebSearch, r.Extra)
		}
	}
}

const responsesSearchResponse = `{"id":"resp_1","object":"response","created_at":1,"status":"completed","model":"gpt","output":[
{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"ev brands","sources":[{"type":"url","url":"https://a.example","title":"A"},{"type":"url","url":"https://b.example"}]}},
{"type":"web_search_call","id":"ws_2","status":"failed","action":{"type":"search","queries":["second"]}},
{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Héllo world [1].","annotations":[{"type":"url_citation","start_index":6,"end_index":11,"url":"https://a.example","title":"A"},{"type":"file_citation","file_id":"f"}]}]}],
"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":15}}`

func searchResponse() *loom.Response {
	return &loom.Response{ID: "resp_1", Model: "gpt", Stop: loom.StopEnd, Usage: loom.Usage{Input: 10, Output: 5, WebSearches: 2},
		Parts: []loom.Part{
			{Kind: loom.PartWebSearch, Search: &loom.Search{ID: "ws_1", Query: "ev brands", Sources: []loom.Source{{URL: "https://a.example", Title: "A"}, {URL: "https://b.example"}}}},
			{Kind: loom.PartWebSearch, Search: &loom.Search{ID: "ws_2", Query: "second", Error: "failed"}},
			{Kind: loom.PartText, Text: "Héllo world [1].", Citations: []loom.Citation{{URL: "https://a.example", Title: "A", Start: 6, End: 11}}},
		}}
}

func TestWebSearchResponsesResponse(t *testing.T) {
	r, err := responses.Dialect.DecodeResponse([]byte(responsesSearchResponse))
	if err != nil {
		t.Fatal(err)
	}
	r.RawStop, r.Created = "", 0
	if want := searchResponse(); !reflect.DeepEqual(r, want) {
		t.Fatalf("decoded\n%+v\nwant\n%+v", r, want)
	}
	u, err := responses.Dialect.ResponseUsage([]byte(responsesSearchResponse))
	if err != nil || u.WebSearches != 2 {
		t.Errorf("usage %+v %v", u, err)
	}
	_, u, err = loom.TranslateResponse([]byte(responsesSearchResponse), responses.Dialect, responses.Dialect, loom.Options{})
	if err != nil || u.WebSearches != 2 {
		t.Errorf("passthrough usage %+v %v", u, err)
	}
	out, err := responses.Dialect.EncodeResponse(searchResponse(), &loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	back, _ := responses.Dialect.DecodeResponse(out)
	back.RawStop = ""
	back.Created = 0
	if !reflect.DeepEqual(back, searchResponse()) {
		t.Errorf("round trip %s", out)
	}
	// A search without an ID gets one.
	out, _ = responses.Dialect.EncodeResponse(&loom.Response{Parts: []loom.Part{{Kind: loom.PartWebSearch, Search: &loom.Search{Query: "q"}}}}, &loom.Options{})
	if !strings.Contains(string(out), `"id":"ws_`) {
		t.Errorf("no ID: %s", out)
	}
}

const anthropicSearchResponse = `{"id":"msg_1","type":"message","role":"assistant","model":"claude","stop_reason":"end_turn","content":[
{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{"query":"ev brands"}},
{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"type":"web_search_result","url":"https://a.example","title":"A","encrypted_content":"e","page_age":"2 days"}]},
{"type":"server_tool_use","id":"srvtoolu_2","name":"web_search","input":{"query":"more"}},
{"type":"web_search_tool_result","tool_use_id":"srvtoolu_2","content":{"type":"web_search_tool_result_error","error_code":"max_uses_exceeded"}},
{"type":"text","text":"Compare "},
{"type":"text","text":"these bränds","citations":[{"type":"web_search_result_location","url":"https://a.example","title":"A","cited_text":"brands are","encrypted_index":"x"},{"type":"char_location","document_index":0}]},
{"type":"server_tool_use","id":"srvtoolu_3","name":"code_execution","input":{}}],
"usage":{"input_tokens":10,"output_tokens":5,"server_tool_use":{"web_search_requests":2}}}`

func TestWebSearchAnthropicResponse(t *testing.T) {
	r, err := anthropic.Dialect.DecodeResponse([]byte(anthropicSearchResponse))
	if err != nil {
		t.Fatal(err)
	}
	if r.Usage.WebSearches != 2 || len(r.Parts) != 5 {
		t.Fatalf("%+v", r)
	}
	if s := r.Parts[0].Search; s.ID != "srvtoolu_1" || s.Query != "ev brands" || !reflect.DeepEqual(s.Sources, []loom.Source{{URL: "https://a.example", Title: "A", PageAge: "2 days"}}) {
		t.Errorf("search %+v", s)
	}
	if s := r.Parts[1].Search; s.Error != "max_uses_exceeded" || s.Query != "more" {
		t.Errorf("failed search %+v", s)
	}
	if c := r.Parts[3].Citations; !reflect.DeepEqual(c, []loom.Citation{{URL: "https://a.example", Title: "A", Snippet: "brands are", End: 12}}) {
		t.Errorf("citations %+v", c)
	}
	if r.Parts[4].Kind != loom.PartToolCall {
		t.Errorf("other server tool %+v", r.Parts[4])
	}
	u, _ := anthropic.Dialect.ResponseUsage([]byte(anthropicSearchResponse))
	if u.WebSearches != 2 {
		t.Errorf("usage %+v", u)
	}
	// Without the usage member the searches are counted.
	r, _ = anthropic.Dialect.DecodeResponse([]byte(strings.Replace(anthropicSearchResponse, `,"server_tool_use":{"web_search_requests":2}`, "", 1)))
	if r.Usage.WebSearches != 2 {
		t.Errorf("counted %+v", r.Usage)
	}
	// A result without its use is a search of its own.
	r, _ = anthropic.Dialect.DecodeResponse([]byte(`{"content":[{"type":"web_search_tool_result","tool_use_id":"x","content":{"type":"web_search_tool_result_error"}}]}`))
	if len(r.Parts) != 1 || r.Parts[0].Search.Error != "unavailable" {
		t.Errorf("orphan %+v", r.Parts)
	}

	// Anthropic to Responses and Chat.
	out, _, err := loom.TranslateResponse([]byte(anthropicSearchResponse), anthropic.Dialect, responses.Dialect, loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(out), `"type":"web_search_call"`) || !strings.Contains(string(out), `"url_citation"`) || !strings.Contains(string(out), `"status":"failed"`) {
		t.Errorf("to responses %s", out)
	}
	out, _, _ = loom.TranslateResponse([]byte(anthropicSearchResponse), anthropic.Dialect, openai.Dialect, loom.Options{})
	m := object(t, out)
	msg := m["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	if msg["content"] != "Compare these bränds" || jsonOf(t, msg["annotations"]) != `[{"type":"url_citation","url_citation":{"end_index":20,"start_index":8,"title":"A","url":"https://a.example"}}]` {
		t.Errorf("to chat %s", out)
	}
}

func TestWebSearchAnthropicEncode(t *testing.T) {
	r := searchResponse()
	r.Parts = append(r.Parts, loom.Part{Kind: loom.PartText, Text: "plain", Citations: []loom.Citation{{URL: "https://u.example", Title: "U"}}})
	out, err := anthropic.Dialect.EncodeResponse(r, &loom.Options{})
	if err != nil {
		t.Fatal(err)
	}
	var w struct {
		Content []map[string]any `json:"content"`
		Usage   map[string]any   `json:"usage"`
	}
	if err := json.Unmarshal(out, &w); err != nil {
		t.Fatal(err)
	}
	types := []string{}
	for _, b := range w.Content {
		types = append(types, b["type"].(string))
	}
	if !slices.Equal(types, []string{"server_tool_use", "web_search_tool_result", "server_tool_use", "web_search_tool_result", "text", "text", "text", "text"}) {
		t.Fatalf("blocks %v\n%s", types, out)
	}
	if w.Content[0]["id"] != w.Content[1]["tool_use_id"] || !strings.HasPrefix(w.Content[0]["id"].(string), "srvtoolu_") || jsonOf(t, w.Content[0]["input"]) != `{"query":"ev brands"}` {
		t.Errorf("use %v %v", w.Content[0], w.Content[1])
	}
	if jsonOf(t, w.Content[1]["content"]) != `[{"encrypted_content":"","title":"A","type":"web_search_result","url":"https://a.example"},{"encrypted_content":"","type":"web_search_result","url":"https://b.example"}]` {
		t.Errorf("results %v", w.Content[1]["content"])
	}
	if jsonOf(t, w.Content[3]["content"]) != `{"error_code":"failed","type":"web_search_tool_result_error"}` {
		t.Errorf("error %v", w.Content[3]["content"])
	}
	if w.Content[4]["text"] != "Héllo " || w.Content[5]["text"] != "world" || w.Content[6]["text"] != " [1]." || w.Content[4]["citations"] != nil {
		t.Errorf("split %v", w.Content[4:7])
	}
	if jsonOf(t, w.Content[5]["citations"]) != `[{"cited_text":"world","encrypted_index":"","title":"A","type":"web_search_result_location","url":"https://a.example"}]` {
		t.Errorf("cited %v", w.Content[5]["citations"])
	}
	if w.Content[7]["text"] != "plain" || len(w.Content[7]["citations"].([]any)) != 1 {
		t.Errorf("unbound %v", w.Content[7])
	}
	if jsonOf(t, w.Usage["server_tool_use"]) != `{"web_search_requests":2}` {
		t.Errorf("usage %v", w.Usage)
	}
	// Decoding it back finds the searches and the citation of "world".
	back, _ := anthropic.Dialect.DecodeResponse(out)
	if back.Usage.WebSearches != 2 || back.Parts[0].Search.Query != "ev brands" || back.Parts[5].Citations[0].End != 5 {
		t.Errorf("back %+v", back)
	}
	// A request history with a search drops it.
	req := `{"model":"m","max_tokens":5,"messages":[{"role":"user","content":"q"},{"role":"assistant","content":` + jsonOf(t, w.Content) + `},{"role":"user","content":"more"}]}`
	enc, err := loom.TranslateRequest([]byte(req), anthropic.Dialect, openai.Dialect, loom.Options{})
	if err != nil || strings.Contains(string(enc), "tool_calls") || !strings.Contains(string(enc), "Héllo world [1].plain") {
		t.Errorf("history %s %v", enc, err)
	}
}

func TestWebSearchChatResponse(t *testing.T) {
	body := `{"id":"c","object":"chat.completion","created":1,"model":"gpt-search","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"See [a](https://a.example).","annotations":[{"type":"url_citation","url_citation":{"start_index":4,"end_index":26,"url":"https://a.example","title":"A"}},{"type":"other"}]}}]}`
	r, err := openai.Dialect.DecodeResponse([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(r.Parts[0].Citations, []loom.Citation{{URL: "https://a.example", Title: "A", Start: 4, End: 26}}) {
		t.Errorf("%+v", r.Parts)
	}
	out, _ := openai.Dialect.EncodeResponse(r, &loom.Options{})
	if !strings.Contains(string(out), `"annotations":[{"type":"url_citation","url_citation":{"start_index":4,"end_index":26,"url":"https://a.example","title":"A"}}]`) {
		t.Errorf("%s", out)
	}
	// Array content: citations go to the part they fall in.
	body = `{"choices":[{"message":{"role":"assistant","content":[{"type":"text","text":"ab"},{"type":"text","text":"cdé"}],"annotations":[{"type":"url_citation","url_citation":{"start_index":2,"end_index":5,"url":"u"}},{"type":"url_citation","url_citation":{"start_index":0,"end_index":1,"url":"v"}},{"type":"url_citation","url_citation":{"start_index":0,"end_index":0,"url":"w"}}]}}]}`
	r, _ = openai.Dialect.DecodeResponse([]byte(body))
	if !reflect.DeepEqual(r.Parts[1].Citations, []loom.Citation{{URL: "u", Start: 0, End: 3}}) || len(r.Parts[0].Citations) != 2 {
		t.Errorf("parts %+v", r.Parts)
	}
	// A refusal has no annotations; a response without text keeps none.
	out, _ = openai.Dialect.EncodeResponse(&loom.Response{Stop: loom.StopRefusal, Parts: []loom.Part{{Kind: loom.PartText, Text: "no", Citations: []loom.Citation{{URL: "u"}}}}}, &loom.Options{})
	if strings.Contains(string(out), "annotations") {
		t.Errorf("refusal %s", out)
	}
	r, _ = openai.Dialect.DecodeResponse([]byte(`{"choices":[{"message":{"role":"assistant","annotations":[{"type":"url_citation","url_citation":{"url":"u"}}]}}]}`))
	if len(r.Parts) != 0 {
		t.Errorf("no text %+v", r.Parts)
	}
}

func TestWebSearchReplay(t *testing.T) {
	for _, d := range []loom.Dialect{responses.Dialect, anthropic.Dialect, openai.Dialect, gemini.Dialect} {
		var w bytes.Buffer
		if err := loom.StreamResponse(&w, searchResponse(), d, loom.Options{IncludeUsage: true}); err != nil {
			t.Fatal(err)
		}
		got := assemble(t, d, w.Bytes())
		var searches []*loom.Search
		var text loom.Part
		for _, p := range got.Parts {
			switch p.Kind {
			case loom.PartWebSearch:
				searches = append(searches, p.Search)
			case loom.PartText:
				text = p
			}
		}
		if text.Text != "Héllo world [1]." {
			t.Errorf("%s: text %q\n%s", d.Name(), text.Text, w.String())
		}
		switch d.Name() {
		case "responses":
			if !reflect.DeepEqual(searches, []*loom.Search{searchResponse().Parts[0].Search, searchResponse().Parts[1].Search}) || got.Usage.WebSearches != 2 {
				t.Errorf("responses searches %+v usage %+v", searches, got.Usage)
			}
			if !reflect.DeepEqual(text.Citations, searchResponse().Parts[2].Citations) {
				t.Errorf("responses citations %+v", text.Citations)
			}
			if !strings.Contains(w.String(), "response.output_text.annotation.added") {
				t.Error("no annotation event")
			}
		case "anthropic":
			want := []*loom.Search{
				{ID: searchResponse().Parts[0].Search.ID, Query: "ev brands", Sources: searchResponse().Parts[0].Search.Sources},
				{ID: "ws_2", Query: "second", Error: "failed"},
			}
			if len(searches) != 2 || searches[0].Query != want[0].Query || !reflect.DeepEqual(searches[0].Sources, want[0].Sources) || searches[1].Error != "failed" || searches[1].Query != "second" {
				t.Errorf("anthropic searches %+v", searches)
			}
			if !reflect.DeepEqual(text.Citations, []loom.Citation{{URL: "https://a.example", Title: "A", Snippet: "world", End: 16}}) || got.Usage.WebSearches != 2 {
				t.Errorf("anthropic citations %+v usage %+v\n%s", text.Citations, got.Usage, w.String())
			}
		case "openai":
			if len(searches) != 0 || !reflect.DeepEqual(text.Citations, searchResponse().Parts[2].Citations) {
				t.Errorf("chat %+v %+v", searches, text.Citations)
			}
		case "gemini":
			if len(searches) != 0 || len(text.Citations) != 0 {
				t.Errorf("gemini %+v", got.Parts)
			}
		}
	}
}

func TestWebSearchStreamDecode(t *testing.T) {
	// Anthropic: the query streams in the server_tool_use input, and the
	// citations of a block come as deltas.
	stream := strings.Join([]string{
		`event: message_start` + "\n" + `data: {"type":"message_start","message":{"id":"m","model":"claude","usage":{"input_tokens":3,"output_tokens":1}}}`,
		`data: {"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":"}}`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"ev\"}"}}`,
		`data: {"type":"content_block_stop","index":0}`,
		`data: {"type":"content_block_start","index":1,"content_block":{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"type":"web_search_result","url":"https://a.example","title":"A"}]}}`,
		`data: {"type":"content_block_stop","index":1}`,
		`data: {"type":"content_block_start","index":2,"content_block":{"type":"text","text":""}}`,
		`data: {"type":"content_block_delta","index":2,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://a.example","title":"A","cited_text":"c"}}}`,
		`data: {"type":"content_block_delta","index":2,"delta":{"type":"citations_delta","citation":{"type":"char_location"}}}`,
		`data: {"type":"content_block_delta","index":2,"delta":{"type":"text_delta","text":"ünï"}}`,
		`data: {"type":"content_block_stop","index":2}`,
		`data: {"type":"content_block_start","index":3,"content_block":{"type":"text","text":"x"}}`,
		`data: {"type":"content_block_delta","index":3,"delta":{"type":"citations_delta","citation":{"type":"web_search_result_location","url":"https://b.example"}}}`,
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":9,"server_tool_use":{"web_search_requests":1}}}`,
		`data: {"type":"message_stop"}`,
	}, "\n\n") + "\n\n"
	got := assemble(t, anthropic.Dialect, []byte(stream))
	if len(got.Parts) != 3 || got.Parts[0].Search.Query != "ev" || got.Parts[0].Search.Sources[0].URL != "https://a.example" {
		t.Fatalf("%+v", got.Parts)
	}
	if !reflect.DeepEqual(got.Parts[1].Citations, []loom.Citation{{URL: "https://a.example", Title: "A", Snippet: "c", End: 3}}) ||
		!reflect.DeepEqual(got.Parts[2].Citations, []loom.Citation{{URL: "https://b.example", End: 1}}) {
		t.Errorf("citations %+v %+v", got.Parts[1].Citations, got.Parts[2].Citations)
	}
	if got.Usage.WebSearches != 1 {
		t.Errorf("usage %+v", got.Usage)
	}
	// Passthrough counts the searches, also without the usage member.
	u, err := loom.TranslateStream(context.Background(), strings.NewReader(stream), anthropic.Dialect, anthropic.Dialect, io.Discard, loom.Options{})
	if err != nil || u.WebSearches != 1 {
		t.Errorf("passthrough %+v %v", u, err)
	}
	u, _ = loom.TranslateStream(context.Background(), strings.NewReader(strings.Replace(stream, `,"server_tool_use":{"web_search_requests":1}`, "", 1)), anthropic.Dialect, anthropic.Dialect, io.Discard, loom.Options{})
	if u.WebSearches != 1 {
		t.Errorf("counted %+v", u)
	}

	// Responses: annotations as events, or only in the finished part.
	for _, announced := range []bool{true, false} {
		ann := `{"type":"url_citation","start_index":0,"end_index":2,"url":"https://a.example","title":"A"}`
		events := []string{
			`{"type":"response.created","response":{"id":"r","model":"gpt","output":[]}}`,
			`{"type":"response.output_item.added","output_index":0,"item":{"type":"web_search_call","id":"ws_1","status":"in_progress"}}`,
			`{"type":"response.output_item.done","output_index":0,"item":{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"q"}}}`,
			`{"type":"response.content_part.added","output_index":1,"content_index":0,"part":{"type":"output_text","text":""}}`,
			`{"type":"response.output_text.delta","output_index":1,"content_index":0,"delta":"hi there"}`,
		}
		if announced {
			events = append(events, `{"type":"response.output_text.annotation.added","output_index":1,"content_index":0,"annotation_index":0,"annotation":`+ann+`}`,
				`{"type":"response.output_text.annotation.added","output_index":9,"content_index":0,"annotation":`+ann+`}`)
		}
		events = append(events,
			`{"type":"response.content_part.done","output_index":1,"content_index":0,"part":{"type":"output_text","text":"hi there","annotations":[`+ann+`]}}`,
			`{"type":"response.completed","response":{"id":"r","status":"completed","output":[{"type":"web_search_call","id":"ws_1"},{"type":"message","content":[]}],"usage":{"input_tokens":1,"output_tokens":2}}}`)
		var b strings.Builder
		for _, e := range events {
			b.WriteString("data: " + e + "\n\n")
		}
		got := assemble(t, responses.Dialect, []byte(b.String()))
		if len(got.Parts) != 2 || got.Parts[0].Search.Query != "q" || !reflect.DeepEqual(got.Parts[1].Citations, []loom.Citation{{URL: "https://a.example", Title: "A", End: 2}}) || got.Usage.WebSearches != 1 {
			t.Errorf("announced=%v: %+v %+v", announced, got.Parts, got.Usage)
		}
		u, err := loom.TranslateStream(context.Background(), strings.NewReader(b.String()), responses.Dialect, responses.Dialect, io.Discard, loom.Options{})
		if err != nil || u.WebSearches != 1 {
			t.Errorf("passthrough %+v %v", u, err)
		}
	}
	// Annotations that only the finished message item carries.
	stream = "data: " + `{"type":"response.output_text.delta","output_index":0,"content_index":0,"delta":"ab"}` + "\n\n" +
		"data: " + `{"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"output_text","text":"ab","annotations":[{"type":"url_citation","start_index":0,"end_index":1,"url":"u"}]}]}}` + "\n\n" +
		"data: " + `{"type":"response.completed","response":{"status":"completed","output":[]}}` + "\n\n"
	got = assemble(t, responses.Dialect, []byte(stream))
	if len(got.Parts) != 1 || len(got.Parts[0].Citations) != 1 {
		t.Errorf("item annotations %+v", got.Parts)
	}

	// Chat Completions: annotations count from the start of the content.
	stream = strings.Join([]string{
		`data: {"id":"c","choices":[{"index":0,"delta":{"reasoning_content":"think"}}]}`,
		`data: {"id":"c","choices":[{"index":0,"delta":{"content":"héllo"}}]}`,
		`data: {"id":"c","choices":[{"index":0,"delta":{"annotations":[{"type":"url_citation","url_citation":{"start_index":1,"end_index":4,"url":"u","title":"T"}},{"type":"x"}]}}]}`,
		`data: {"id":"c","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		`data: [DONE]`,
	}, "\n\n") + "\n\n"
	got = assemble(t, openai.Dialect, []byte(stream))
	if len(got.Parts) != 2 || !reflect.DeepEqual(got.Parts[1].Citations, []loom.Citation{{URL: "u", Title: "T", Start: 1, End: 4}}) {
		t.Errorf("chat %+v", got.Parts)
	}
	out := translateString(t, stream, openai.Dialect, responses.Dialect)
	if !strings.Contains(out, `"annotation":{"type":"url_citation","start_index":1,"end_index":4,"url":"u","title":"T"}`) {
		t.Errorf("chat to responses %s", out)
	}
}

func translateString(t *testing.T, in string, from, to loom.Dialect) string {
	t.Helper()
	var w bytes.Buffer
	if _, err := loom.TranslateStream(context.Background(), strings.NewReader(in), from, to, &w, loom.Options{}); err != nil {
		t.Fatal(err)
	}
	return w.String()
}

func TestWebSearchStreamEncoders(t *testing.T) {
	text := loom.Citation{URL: "u", Title: "T", Start: 0, End: 1}
	// A citation after its part stopped: Responses patches the finished
	// item, Chat still sends it, Anthropic drops it.
	events := []loom.Event{
		{Kind: loom.EventStart, ID: "r", Model: "m"},
		{Kind: loom.EventPartStart, Index: 0, Part: loom.PartText},
		{Kind: loom.EventText, Index: 0, Text: "ab"},
		{Kind: loom.EventPartStop, Index: 0},
		{Kind: loom.EventCitation, Index: 0, Citation: &text},
		{Kind: loom.EventCitation, Index: 7, Citation: &text},
		{Kind: loom.EventCitation, Index: 0},
		{Kind: loom.EventPartStart, Index: 1, Part: loom.PartWebSearch},
		{Kind: loom.EventPartStop, Index: 1},
		{Kind: loom.EventStop, Stop: loom.StopEnd},
	}
	for _, d := range []loom.Dialect{responses.Dialect, anthropic.Dialect, openai.Dialect, gemini.Dialect} {
		var w bytes.Buffer
		enc := d.NewStreamEncoder(&w, &loom.Options{})
		for _, e := range events {
			if err := enc.Encode(e); err != nil {
				t.Fatal(err)
			}
		}
		if err := enc.Close(); err != nil {
			t.Fatal(err)
		}
		got := assemble(t, d, w.Bytes())
		var cites int
		for _, p := range got.Parts {
			cites += len(p.Citations)
		}
		want := map[string]int{"responses": 0, "anthropic": 0, "openai": 2, "gemini": 0}[d.Name()]
		if cites != want {
			t.Errorf("%s: %d citations\n%s", d.Name(), cites, w.String())
		}
		if d.Name() == "responses" && !strings.Contains(w.String(), `"annotations":[{"type":"url_citation"`) {
			t.Errorf("finished item not patched\n%s", w.String())
		}
	}
	// A Chat citation of a part never sent counts from the content so far.
	var w bytes.Buffer
	enc := openai.Dialect.NewStreamEncoder(&w, &loom.Options{})
	_ = enc.Encode(loom.Event{Kind: loom.EventText, Index: 0, Text: "abc"})
	_ = enc.Encode(loom.Event{Kind: loom.EventCitation, Index: 3, Citation: &text})
	_ = enc.Close()
	if !strings.Contains(w.String(), `"start_index":3,"end_index":4`) {
		t.Errorf("%s", w.String())
	}
}

func TestEventsReplayAllParts(t *testing.T) {
	r := &loom.Response{ID: "msg_x", Model: "m", Stop: loom.StopToolUse, Usage: loom.Usage{Input: 1, Output: 2},
		Parts: []loom.Part{
			{Kind: loom.PartThinking, Text: "hmm", Signature: loom.Signature{Origin: "anthropic", Value: "sig"}},
			{Kind: loom.PartRedactedThinking, Signature: loom.Signature{Origin: "anthropic", Value: "red"}},
			{Kind: loom.PartText, Text: ""},
			{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: "toolu_1", Name: "f", Args: []byte(`{"a":1}`)}},
		}}
	events := loom.Events(r)
	if events[0].Kind != loom.EventStart || events[len(events)-1].Kind != loom.EventStop || events[len(events)-2].Usage != r.Usage {
		t.Fatalf("%+v", events)
	}
	var w bytes.Buffer
	if err := loom.StreamResponse(&w, r, anthropic.Dialect, loom.Options{}); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"thinking":"hmm"`, `"signature":"sig"`, `"data":"red"`, `"partial_json":"{\"a\":1}"`, `"stop_reason":"tool_use"`} {
		if !strings.Contains(w.String(), want) {
			t.Errorf("missing %s\n%s", want, w.String())
		}
	}
}
