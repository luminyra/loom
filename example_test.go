package loom_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

// Serve a Claude Code request from an OpenAI-compatible upstream.
func ExampleTranslateRequest() {
	body := []byte(`{"model":"claude-sonnet-4-5","max_tokens":1024,"system":"Be brief.",
		"messages":[{"role":"user","content":"Hi"}]}`)

	info, _ := loom.Peek(body)
	fmt.Println("client asked for", info.Model)

	out, err := loom.TranslateRequest(body, anthropic.Dialect, openai.Compat, loom.Options{Model: "deepseek-chat"})
	if err != nil {
		panic(err)
	}
	fmt.Println(string(out))
	// Output:
	// client asked for claude-sonnet-4-5
	// {"model":"deepseek-chat","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"}],"max_tokens":1024}
}

// Requests between the same dialect pass through with only the model
// replaced; members loom does not know survive.
func ExampleTranslateRequest_passthrough() {
	body := []byte(`{"model":"gpt-5","input":"Hi","service_tier":"flex"}`)
	out, _ := loom.TranslateRequest(body, responses.Dialect, responses.Dialect, loom.Options{Model: "gpt-5-mini"})
	fmt.Println(string(out))
	// Output:
	// {"model":"gpt-5-mini","input":"Hi","service_tier":"flex"}
}

// Translate an upstream's event stream for the client and read the usage
// for billing.
func ExampleTranslateStream() {
	upstream := strings.NewReader(
		"data: {\"id\":\"c1\",\"model\":\"deepseek-chat\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}]}\n\n" +
			"data: {\"id\":\"c1\",\"model\":\"deepseek-chat\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n" +
			"data: {\"id\":\"c1\",\"model\":\"deepseek-chat\",\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":1,\"total_tokens\":13,\"prompt_tokens_details\":{\"cached_tokens\":8}}}\n\n" +
			"data: [DONE]\n\n")
	var client bytes.Buffer // an http.ResponseWriter in a gateway
	usage, err := loom.TranslateStream(context.Background(), upstream, openai.Compat, anthropic.Dialect, &client, loom.Options{Model: "claude-sonnet-4-5"})
	if err != nil {
		panic(err)
	}
	fmt.Printf("%+v\n", usage)
	for line := range strings.Lines(client.String()) {
		if strings.HasPrefix(line, "event:") {
			fmt.Print(line)
		}
	}
	// Output:
	// {Input:4 CacheRead:8 CacheWrite5m:0 CacheWrite1h:0 Output:1 Reasoning:0 WebSearches:0 OtherCalls:0 ServiceTier:}
	// event: message_start
	// event: content_block_start
	// event: content_block_delta
	// event: content_block_stop
	// event: message_delta
	// event: message_stop
}

// Read who answered and why it stopped, for a trace span's gen_ai.response
// attributes. The model is the upstream's, not the alias the client sees.
func ExampleSummary() {
	body := []byte(`{"id":"chatcmpl-7","model":"deepseek-chat-v3","choices":[{"index":0,
		"message":{"role":"assistant","content":"Hi"},"finish_reason":"length"}],
		"usage":{"prompt_tokens":9,"completion_tokens":1}}`)
	var sum loom.Summary
	_, _, err := loom.TranslateResponse(body, openai.Compat, anthropic.Dialect, loom.Options{Model: "claude-sonnet-4-5", Summary: &sum})
	if err != nil {
		panic(err)
	}
	fmt.Println(sum.ID, sum.Model)
	fmt.Println(sum.Stop, "/", sum.RawStop)
	// Output:
	// chatcmpl-7 deepseek-chat-v3
	// max tokens / length
}

// Translate an upstream error so that the client's SDK understands it.
func ExampleTranslateError() {
	status, body := loom.TranslateError(429,
		[]byte(`{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}}`),
		gemini.Dialect, anthropic.Dialect)
	fmt.Println(status, string(body))
	// Output:
	// 429 {"type":"error","error":{"type":"rate_limit_error","message":"Quota exceeded"}}
}

// Refuse a translation that would drop something the client asked for.
func ExampleStrict() {
	body := []byte(`{"model":"gpt-4.1","messages":[{"role":"user","content":"Hi"}],"seed":7}`)
	_, err := loom.TranslateRequest(body, openai.Dialect, anthropic.Dialect, loom.Options{Loss: loom.Strict})
	fmt.Println(err, errors.Is(err, loom.ErrLossy))
	// Output:
	// loom: lossy conversion: openai seed true
}
