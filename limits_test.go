package loom_test

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/luminyra/loom"
	"github.com/luminyra/loom/anthropic"
	"github.com/luminyra/loom/gemini"
	"github.com/luminyra/loom/openai"
	"github.com/luminyra/loom/responses"
)

func nested(depth int, open, inner, end string) string {
	return strings.Repeat(open, depth) + inner + strings.Repeat(end, depth)
}

// A body nests at most 200 levels, in any place.
func TestRequestDepth(t *testing.T) {
	for _, d := range []loom.Dialect{openai.Dialect, responses.Dialect, anthropic.Dialect, gemini.Dialect} {
		for depth, ok := range map[int]bool{190: true, 250: false} {
			body := `{"x":"\"{[","y":` + nested(depth, `[`, `1`, `]`) + `}`
			_, err := d.DecodeRequest([]byte(body))
			if ok != (err == nil) || !ok && !errors.Is(err, loom.ErrMalformed) {
				t.Errorf("%s at %d: %v", d.Name(), depth, err)
			}
			if _, err := loom.Peek([]byte(body)); ok != (err == nil) {
				t.Errorf("Peek at %d: %v", depth, err)
			}
		}
	}
	if _, err := loom.Peek([]byte(`{"text":"` + strings.Repeat(`[{\"`, 500) + `"}`)); err != nil {
		t.Errorf("brackets in a string: %v", err)
	}
}

// Decoding a nested schema or tool result copies its content a few times, not
// once a level.
func TestNestedRequestMemory(t *testing.T) {
	big := strings.Repeat("x", 1<<20)
	for name, c := range map[string]struct {
		d    loom.Dialect
		body string
	}{
		"schema": {gemini.Dialect, `{"tools":[{"functionDeclarations":[{"name":"f","parameters":` + nested(190, `{"type":"ARRAY","items":`, `{"description":"`+big+`"}`, `}`) + `}]}]}`},
		"results": {anthropic.Dialect, `{"messages":[{"role":"user","content":` +
			nested(90, `[{"type":"tool_result","tool_use_id":"t","content":`, `"`+big+`"`, `}]`) + `}]}`},
	} {
		t.Run(name, func(t *testing.T) {
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			if _, err := c.d.DecodeRequest([]byte(c.body)); err != nil {
				t.Fatal(err)
			}
			runtime.ReadMemStats(&after)
			if got := after.TotalAlloc - before.TotalAlloc; got > 30<<20 {
				t.Errorf("%d MiB allocated for a body of 1 MiB", got>>20)
			}
		})
	}
}

// The time to read a request grows with its size, not with its square.
func TestManyCallsTakeLinearTime(t *testing.T) {
	bodies := func(n int) map[string]string {
		var calls, tools, contents, answers, searches strings.Builder
		for i := range n {
			sep := ","
			if i == 0 {
				sep = ""
			}
			fmt.Fprintf(&calls, `%s{"id":"%d"}`, sep, i)
			fmt.Fprintf(&tools, `,{"role":"tool","tool_call_id":"%d","content":"r"}`, n-1-i)
			fmt.Fprintf(&searches, `%s{"type":"web_search_tool_result","tool_use_id":"%d","content":[]}`, sep, i)
			fmt.Fprintf(&contents, `%s{"functionCall":{"id":"%d","name":"f"}}`, sep, i)
			fmt.Fprintf(&answers, `%s{"functionResponse":{"id":"%d","name":"f","response":{}}}`, sep, n-1-i)
		}
		return map[string]string{
			"calls":    `{"messages":[{"role":"assistant","tool_calls":[` + calls.String() + `]}` + tools.String() + `]}`,
			"searches": `{"messages":[{"role":"user","content":[` + searches.String() + `]}]}`,
			"gemini":   `{"contents":[{"role":"model","parts":[` + contents.String() + `]},{"role":"user","parts":[` + answers.String() + `]}]}`,
		}
	}
	small, large := bodies(5_000), bodies(40_000)
	for name, c := range map[string]struct{ from, to loom.Dialect }{
		"calls":    {openai.Dialect, anthropic.Dialect},
		"searches": {anthropic.Dialect, openai.Dialect},
		"gemini":   {gemini.Dialect, openai.Dialect},
	} {
		t.Run(name, func(t *testing.T) {
			// The fastest of a few runs, as others may use the machine.
			fastest := func(body string) time.Duration {
				best := time.Hour
				for range 3 {
					start := time.Now()
					if _, err := loom.TranslateRequest([]byte(body), c.from, c.to, loom.Options{Model: "m"}); err != nil {
						t.Fatal(err)
					}
					best = min(best, time.Since(start))
				}
				return best
			}
			if a, b := fastest(small[name]), fastest(large[name]); b > 24*a {
				t.Errorf("eight times the calls take %v, not %v", b, a)
			}
		})
	}
}

// Results without an ID answer the earliest call of their name that no
// result named.
func TestGeminiResultsInOrder(t *testing.T) {
	req, err := gemini.Dialect.DecodeRequest([]byte(`{"contents":[{"role":"model","parts":[{"functionCall":{"id":"a","name":"f"}},{"functionCall":{"id":"b","name":"f"}},{"functionCall":{"id":"c","name":"f"}}]},
		{"role":"user","parts":[{"functionResponse":{"id":"a","name":"f","response":{}}},{"functionResponse":{"name":"f","response":{}}},{"functionResponse":{"name":"f","response":{}}},{"functionResponse":{"name":"f","response":{}}}]}]}`))
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, p := range req.Messages[1].Parts {
		got = append(got, p.ToolResult.CallID)
	}
	if strings.Join(got, ",") != "a,b,c," {
		t.Errorf("%q", got)
	}
}
