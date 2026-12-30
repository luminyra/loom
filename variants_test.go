package loom_test

import (
	"encoding/json/jsontext"
	"errors"
	"reflect"
	"strings"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

// TestRoundTrip decodes each fixture, encodes it in the same dialect and
// decodes it again: the neutral form must not change.
func TestRoundTrip(t *testing.T) {
	for _, d := range dialects {
		req, err := d.DecodeRequest(fixture(t, d, "request.json"))
		if err != nil {
			t.Fatal(err)
		}
		body, err := d.EncodeRequest(req, nil)
		if err != nil {
			t.Fatal(err)
		}
		again, err := d.DecodeRequest(body)
		if err != nil {
			t.Fatal(err)
		}
		if d.Name() == "gemini" {
			// Thinking without a Gemini signature does not go back to Gemini.
			req.Messages[1].Parts = req.Messages[1].Parts[1:]
		}
		if !reflect.DeepEqual(norm(req), norm(again)) {
			t.Errorf("%s request changed:\n%+v\n%+v\n%s", d.Name(), req, again, body)
		}
		resp, err := d.DecodeResponse(fixture(t, d, "response.json"))
		if err != nil {
			t.Fatal(err)
		}
		body, err = d.EncodeResponse(resp, nil)
		if err != nil {
			t.Fatal(err)
		}
		r2, err := d.DecodeResponse(body)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(normResp(resp), normResp(r2)) {
			t.Errorf("%s response changed:\n%+v\n%+v", d.Name(), resp, r2)
		}
	}
}

func normResp(r *loom.Response) *loom.Response {
	c := *r
	c.Usage.ServiceTier = "" // the upstream's, not a client's
	c.Parts = norm(&loom.Request{Messages: []loom.Message{{Parts: r.Parts}}}).Messages[0].Parts
	return &c
}

// norm compacts JSON values so that formatting does not count.
func norm(r *loom.Request) *loom.Request {
	c := *r
	c.Messages = nil
	for _, m := range r.Messages {
		var parts []loom.Part
		for _, p := range m.Parts {
			if p.ToolCall != nil {
				tc := *p.ToolCall
				tc.Args = compact(tc.Args)
				p.ToolCall = &tc
			}
			parts = append(parts, p)
		}
		c.Messages = append(c.Messages, loom.Message{Role: m.Role, Parts: parts})
	}
	c.Tools = nil
	for _, t := range r.Tools {
		t.Parameters = compact(t.Parameters)
		c.Tools = append(c.Tools, t)
	}
	if c.Format != nil {
		f := *c.Format
		f.Schema = compact(f.Schema)
		c.Format = &f
	}
	if c.Extra.Members != nil {
		c.Extra.Members = nil
		for k, v := range r.Extra.Members {
			if c.Extra.Members == nil {
				c.Extra.Members = map[string]jsontext.Value{}
			}
			c.Extra.Members[k] = compact(v)
		}
	}
	return &c
}

func compact(v []byte) []byte {
	if len(v) == 0 {
		return nil
	}
	b := []byte(strings.Join(strings.Fields(string(v)), ""))
	return b
}

func TestDecodeRequestVariants(t *testing.T) {
	cases := []struct {
		d     loom.Dialect
		body  string
		check func(*loom.Request) bool
	}{
		{openai.Dialect, `{"model":"m","messages":[{"role":"user","content":null},{"role":"assistant","content":[{"type":"refusal","refusal":"no"},{"type":"output_text","text":"x"}],"refusal":"r","reasoning":"why"},{"role":"function","content":"legacy"}],"stop":"S","tool_choice":"none","reasoning_effort":"none","response_format":{"type":"json_object"},"tools":[{"type":"custom","custom":{}}]}`,
			func(r *loom.Request) bool {
				return r.Stop[0] == "S" && r.ToolChoice.Mode == loom.ToolNone && r.Reasoning.Disabled && r.Format.Kind == loom.FormatJSON && len(r.Tools) == 0 && len(r.Messages) == 2 && r.Messages[1].Parts[0].Kind == loom.PartThinking && len(r.Messages[1].Parts) == 4
			}},
		{openai.Dialect, `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url"},{"type":"file"},{"type":"file","file":{"file_data":"JVBE","filename":"a"}},{"type":"file","file":{"file_id":"f1"}},{"type":"input_audio","input_audio":{}}]},{"role":"tool","tool_call_id":"x","content":"orphan"},{"role":"tool","tool_call_id":"y","content":"two"}],"tool_choice":"required"}`,
			func(r *loom.Request) bool {
				p := r.Messages[0].Parts
				return len(p) == 2 && p[0].Media.Data == "JVBE" && p[1].Media.FileID == "f1" && r.ToolChoice.Mode == loom.ToolRequired && len(r.Messages[1].Parts) == 2
			}},
		{openai.Dialect, `{"model":"m","messages":[],"tool_choice":{"type":"function","function":{"name":"f"}},"max_tokens":5,"stop":null}`,
			func(r *loom.Request) bool { return r.ToolChoice.Name == "f" && r.MaxTokens == 5 && r.Stop == nil }},
		{anthropic.Dialect, `{"model":"m","max_tokens":5,"system":"s","thinking":{"type":"disabled"},"tool_choice":{"type":"any","disable_parallel_tool_use":true},"messages":[{"role":"user","content":"hi"},{"role":"user","content":[{"type":"document","source":{"type":"text","data":"plain doc"}},{"type":"image","source":{"type":"url","url":"https://x"}},{"type":"document","source":{"type":"file","file_id":"f"}},{"type":"tool_result","tool_use_id":"t","content":[{"type":"text","text":"a"}]},{"type":"tool_result","tool_use_id":"u"},{"type":"redacted_thinking","data":"r"},{"type":"mystery"}]}]}`,
			func(r *loom.Request) bool {
				p := r.Messages[1].Parts
				return r.System[0].Text == "s" && r.Reasoning.Disabled && r.ToolChoice.Mode == loom.ToolRequired && !*r.ParallelToolCalls && p[0].Text == "plain doc" && p[1].Media.URL == "https://x" && p[2].Media.FileID == "f" && p[5].Kind == loom.PartRedactedThinking && len(p) == 6
			}},
		{anthropic.Dialect, `{"model":"m","max_tokens":5,"thinking":{"type":"adaptive"},"tool_choice":{"type":"none"},"output_format":{"type":"json_schema","schema":{}},"messages":[],"system":null}`,
			func(r *loom.Request) bool {
				return r.Reasoning != nil && !r.Reasoning.Disabled && r.ToolChoice.Mode == loom.ToolNone && r.Format.Kind == loom.FormatJSONSchema
			}},
		{anthropic.Dialect, `{"model":"m","max_tokens":5,"tool_choice":{"type":"tool","name":"f"},"messages":[{"role":"assistant","content":null}]}`,
			func(r *loom.Request) bool { return r.ToolChoice.Name == "f" && len(r.Messages[0].Parts) == 0 }},
		{responses.Dialect, `{"model":"m","input":"just text","reasoning":{"effort":"none"},"text":{"format":{"type":"json_object"}},"tool_choice":"required"}`,
			func(r *loom.Request) bool {
				return r.Messages[0].Parts[0].Text == "just text" && r.Reasoning.Disabled && r.Format.Kind == loom.FormatJSON && r.ToolChoice.Mode == loom.ToolRequired
			}},
		{responses.Dialect, `{"model":"m","input":[{"type":"message","role":"developer","content":"dev"},{"type":"function_call_output","call_id":"c","output":[{"type":"input_text","text":"a"},{"type":"input_image","image_url":"https://i"},{"type":"input_file","file_data":"JVBE","filename":"f"},{"type":"input_file","file_id":"fid"}]},{"type":"function_call","call_id":"d","name":"f"},{"type":"reasoning","content":[{"type":"reasoning_text","text":"raw"}]},{"type":"function_call_output","call_id":"e","output":null}],"tool_choice":{"type":"function","name":"f"}}`,
			func(r *loom.Request) bool {
				return r.System[0].Text == "dev" && len(r.Messages[0].Parts[0].ToolResult.Content) == 4 && r.ToolChoice.Name == "f" && r.Messages[1].Parts[1].Text == "raw"
			}},
		{responses.Dialect, `{"model":"m","input":[],"tool_choice":{"type":"web_search"}}`,
			func(r *loom.Request) bool { return r.ToolChoice == nil }},
		{gemini.Dialect, `{"system_instruction":{"parts":[{"text":"s"}]},"contents":[{"role":"user","parts":[{"file_data":{"mime_type":"application/pdf","file_uri":"gs://x"}},{"inline_data":{"mime_type":"image/jpeg","data":"AA"}}]},{"role":"model","parts":[{"function_call":{"id":"c9","name":"f","args":{}}},{"thought_signature":"lonely"}]},{"role":"user","parts":[{"function_response":{"id":"c9","name":"f","response":{"error":"bad"}}},{"functionResponse":{"name":"g","response":{"a":1,"b":2}}}]}],"generation_config":{"response_mime_type":"application/json","thinking_config":{"thinking_budget":0}},"tool_config":{"function_calling_config":{"mode":"ANY","allowed_function_names":["f"]}}}`,
			func(r *loom.Request) bool {
				m := r.Messages
				return r.System[0].Text == "s" && m[0].Parts[0].Kind == loom.PartFile && m[0].Parts[1].Kind == loom.PartImage &&
					m[1].Parts[0].ToolCall.ID == "c9" && m[1].Parts[1].Kind == loom.PartThinking && m[2].Parts[0].ToolResult.IsError &&
					m[2].Parts[1].ToolResult.Content[0].Text == `{"a":1,"b":2}` && r.Format.Kind == loom.FormatJSON && r.Reasoning.Disabled && r.ToolChoice.Name == "f"
			}},
		{gemini.Dialect, `{"contents":[],"generationConfig":{"responseSchema":{"type":"OBJECT"},"thinkingConfig":{"thinkingLevel":"high","thinkingBudget":-1}},"toolConfig":{"functionCallingConfig":{"mode":"NONE"}}}`,
			func(r *loom.Request) bool {
				return r.Format.Kind == loom.FormatJSONSchema && r.Reasoning.Effort == "high" && r.ToolChoice.Mode == loom.ToolNone
			}},
		{gemini.Dialect, `{"contents":[],"toolConfig":{"functionCallingConfig":{"mode":"any"}}}`,
			func(r *loom.Request) bool { return r.ToolChoice.Mode == loom.ToolRequired }},
		{gemini.Dialect, `{"contents":[],"toolConfig":{"functionCallingConfig":{"mode":"AUTO"}}}`,
			func(r *loom.Request) bool { return r.ToolChoice.Mode == loom.ToolAuto }},
	}
	for i, c := range cases {
		r, err := c.d.DecodeRequest([]byte(c.body))
		if err != nil {
			t.Fatalf("case %d (%s): %v", i, c.d.Name(), err)
		}
		if !c.check(r) {
			t.Errorf("case %d (%s): unexpected %+v", i, c.d.Name(), r)
		}
		// Every variant encodes in every dialect.
		r.Messages = loom.PairToolCalls(r.Messages)
		for _, to := range dialects {
			if _, err := to.EncodeRequest(r, nil); err != nil {
				t.Errorf("case %d to %s: %v", i, to.Name(), err)
			}
		}
	}
}

func TestDecodeMalformed(t *testing.T) {
	bad := []string{`[`, `{"messages":"x"}`, `{"contents":"x"}`, `{"input":5}`, `{"system":5}`, `{"stop":5}`, `{"stop":[5]}`, `{"tool_choice":5}`, `{"tool_choice":{"function":5}}`, `{"messages":[{"role":"user","content":5}]}`}
	for _, d := range dialects {
		n := 0
		for _, b := range bad {
			if _, err := d.DecodeRequest([]byte(b)); err != nil {
				n++
				if !errors.Is(err, loom.ErrMalformed) {
					t.Errorf("%s %s: %v", d.Name(), b, err)
				}
			}
		}
		if n == 0 {
			t.Errorf("%s accepted every malformed body", d.Name())
		}
		for _, f := range []func([]byte) error{
			func(b []byte) error { _, err := d.DecodeResponse(b); return err },
			func(b []byte) error { _, err := d.ResponseUsage(b); return err },
		} {
			if err := f([]byte(`{`)); !errors.Is(err, loom.ErrMalformed) {
				t.Errorf("%s: %v", d.Name(), err)
			}
		}
	}
	// Bad tool choices and stops in OpenAI-style requests.
	for _, b := range []string{`{"tool_choice":"\u"}`, `{"stop":"\u"}`, `{"input":[{"type":"function_call_output","output":"\u"}]}`} {
		for _, d := range []loom.Dialect{openai.Dialect, responses.Dialect} {
			_, _ = d.DecodeRequest([]byte(b))
		}
	}
	if _, err := responses.Dialect.DecodeRequest([]byte(`{"model":"m","previous_response_id":"resp_1"}`)); !errors.Is(err, loom.ErrStateful) {
		t.Errorf("previous_response_id: %v", err)
	}
	if _, err := responses.Dialect.DecodeRequest([]byte(`{"model":"m","input":[{"type":"item_reference","id":"x"}]}`)); !errors.Is(err, loom.ErrStateful) {
		t.Errorf("item_reference: %v", err)
	}
	if _, err := loom.TranslateRequest([]byte(`{"model":"m","conversation":"conv_1"}`), responses.Dialect, anthropic.Dialect, loom.Options{}); !errors.Is(err, loom.ErrStateful) {
		t.Errorf("conversation: %v", err)
	}
	if _, _, err := loom.TranslateResponse([]byte(`{`), anthropic.Dialect, openai.Dialect, loom.Options{}); !errors.Is(err, loom.ErrMalformed) {
		t.Errorf("response: %v", err)
	}
}

func TestResponseVariants(t *testing.T) {
	r, err := openai.Dialect.DecodeResponse([]byte(`{"id":"c","choices":[{"message":{"role":"assistant","content":null,"refusal":"no","reasoning_content":"r"},"finish_reason":"stop"}]}`))
	if err != nil || r.Stop != loom.StopRefusal || r.Parts[0].Kind != loom.PartThinking || r.Parts[1].Text != "no" {
		t.Errorf("openai refusal: %+v %v", r, err)
	}
	if r, _ := openai.Dialect.DecodeResponse([]byte(`{"id":"c","choices":[]}`)); r.Stop != loom.StopEnd {
		t.Errorf("no choices: %+v", r)
	}
	r, _ = responses.Dialect.DecodeResponse([]byte(`{"id":"r","status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[{"type":"message","content":[{"type":"refusal","refusal":"no"}]}]}`))
	if r.Stop != loom.StopContentFilter || r.Parts[0].Text != "no" {
		t.Errorf("responses filter: %+v", r)
	}
	r, _ = responses.Dialect.DecodeResponse([]byte(`{"id":"r","status":"completed","output":[{"type":"message","content":[{"type":"refusal","refusal":"no"}]}]}`))
	if r.Stop != loom.StopRefusal {
		t.Errorf("responses refusal: %+v", r)
	}
	r, _ = gemini.Dialect.DecodeResponse([]byte(`{"candidates":[],"promptFeedback":{"blockReason":"SAFETY"}}`))
	if r.Stop != loom.StopContentFilter {
		t.Errorf("gemini blocked: %+v", r)
	}
	r, _ = gemini.Dialect.DecodeResponse([]byte(`{"candidates":[]}`))
	if r.Stop != loom.StopEnd {
		t.Errorf("gemini empty: %+v", r)
	}
	r, _ = anthropic.Dialect.DecodeResponse([]byte(`{"id":"m","content":[],"stop_reason":"model_context_window_exceeded","usage":{"input_tokens":1,"cache_creation_input_tokens":4,"output_tokens":2}}`))
	if r.Stop != loom.StopMaxTokens || r.Usage.CacheWrite5m != 4 {
		t.Errorf("anthropic: %+v", r)
	}
	if r, _ := anthropic.Dialect.DecodeResponse([]byte(`{"id":"m","content":[]}`)); r.Stop != loom.StopEnd {
		t.Errorf("anthropic no stop: %+v", r)
	}
	// Responses without IDs or times get generated ones.
	for _, d := range dialects {
		body, err := d.EncodeResponse(&loom.Response{Usage: loom.Usage{Input: 1, CacheWrite1h: 2, Output: 3}, Parts: []loom.Part{{Kind: loom.PartRedactedThinking, Signature: loom.Signature{Origin: "anthropic", Value: "x"}}}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		u, err := d.ResponseUsage(body)
		if err != nil || u.TotalInput() != 3 || u.Output != 3 {
			t.Errorf("%s usage %+v %v: %s", d.Name(), u, err, body)
		}
	}
}

func TestReasoning(t *testing.T) {
	cases := []struct {
		r      loom.Reasoning
		budget int
		level  string
	}{
		{loom.Reasoning{}, 8192, "medium"},
		{loom.Reasoning{Effort: "minimal"}, 1024, "minimal"},
		{loom.Reasoning{Effort: "xhigh"}, 24576, "xhigh"},
		{loom.Reasoning{Effort: "max"}, 24576, "max"},
		{loom.Reasoning{BudgetTokens: 3000}, 3000, "medium"},
		{loom.Reasoning{BudgetTokens: 100000}, 100000, "high"},
	}
	for _, c := range cases {
		if b := c.r.Budget(); b != c.budget {
			t.Errorf("%+v Budget = %d", c.r, b)
		}
		if l := c.r.Level(); l != c.level {
			t.Errorf("%+v Level = %s", c.r, l)
		}
	}
	u := loom.Usage{Input: 1, CacheRead: 2, CacheWrite5m: 3, CacheWrite1h: 4, Output: 5}
	if u.TotalInput() != 10 || u.Total() != 15 || u.IsZero() || !(loom.Usage{}).IsZero() {
		t.Error("Usage")
	}
	if (loom.Extra{Dialect: "a", Members: map[string]jsontext.Value{"x": nil}}).For("b") != nil {
		t.Error("Extra.For")
	}
}

func TestOptionsDefaults(t *testing.T) {
	var o *loom.Options
	if o.DefaultMaxTokens() != 8192 || o.ModelOr("m") != "m" || o.Lose("x") != nil || o.LoseExtra("a", loom.Extra{}) != nil {
		t.Error("nil Options")
	}
	o = &loom.Options{MaxTokens: 100, Model: "alias"}
	if o.DefaultMaxTokens() != 100 || o.ModelOr("m") != "alias" {
		t.Error("Options")
	}
}
