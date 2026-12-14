package loom_test

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/openai"
)

func TestSmoke(t *testing.T) {
	body := `{"model":"claude-x","max_tokens":100,"system":"be nice","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"text","text":"calling"},{"type":"tool_use","id":"toolu_1","name":"get","input":{"a":1}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"42"},{"type":"text","text":"thanks"}]}],"tools":[{"name":"get","input_schema":{"type":"object"}}],"stream":true}`
	out, err := loom.TranslateRequest([]byte(body), anthropic.Dialect, openai.Dialect, loom.Options{Model: "gpt-x"})
	if err != nil {
		t.Fatal(err)
	}
	t.Log(string(out))
	back, err := loom.TranslateRequest(out, openai.Dialect, anthropic.Dialect, loom.Options{})
	t.Log(string(back), err)
	stream := "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-x\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n" +
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-x\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hel\"},\"finish_reason\":null}]}\n\n" +
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-x\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n" +
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-x\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"a\\\":1}\"}}]},\"finish_reason\":null}]}\n\n" +
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-x\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n" +
		"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-x\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15,\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\n" +
		"data: [DONE]\n\n"
	var buf bytes.Buffer
	u, err := loom.TranslateStream(context.Background(), strings.NewReader(stream), openai.Dialect, anthropic.Dialect, &buf, loom.Options{Model: "claude-x"})
	t.Log(buf.String(), u, err)
	var buf2 bytes.Buffer
	u, err = loom.TranslateStream(context.Background(), bytes.NewReader(buf.Bytes()), anthropic.Dialect, openai.Dialect, &buf2, loom.Options{IncludeUsage: true})
	t.Log(buf2.String(), u, err)
}
