package loom_test

import (
	"strings"
	"testing"

	"github.com/luminyra/loom"
)

func call(id, name string) loom.Part {
	return loom.Part{Kind: loom.PartToolCall, ToolCall: &loom.ToolCall{ID: id, Name: name}}
}

func result(id, text string) loom.Part {
	return loom.Part{Kind: loom.PartToolResult, ToolResult: &loom.ToolResult{CallID: id, Content: []loom.Part{loom.Text(text)}}}
}

func user(parts ...loom.Part) loom.Message { return loom.Message{Role: loom.RoleUser, Parts: parts} }

func assistant(parts ...loom.Part) loom.Message {
	return loom.Message{Role: loom.RoleAssistant, Parts: parts}
}

// trace renders a conversation compactly: roles, calls (c:id), results
// (r:id), errors (e:id) and text (t).
func trace(msgs []loom.Message) string {
	var b strings.Builder
	for i, m := range msgs {
		if i > 0 {
			b.WriteByte(' ')
		}
		b.WriteString(string(m.Role[0]))
		b.WriteByte('(')
		for j, p := range m.Parts {
			if j > 0 {
				b.WriteByte(',')
			}
			switch p.Kind {
			case loom.PartToolCall:
				b.WriteString("c:" + p.ToolCall.ID)
			case loom.PartToolResult:
				if p.ToolResult.IsError {
					b.WriteString("e:" + p.ToolResult.CallID)
				} else {
					b.WriteString("r:" + p.ToolResult.CallID)
				}
			case loom.PartThinking:
				b.WriteString("th")
			default:
				b.WriteString("t")
			}
		}
		b.WriteByte(')')
	}
	return b.String()
}

func TestPairToolCalls(t *testing.T) {
	cases := map[string]struct {
		in   []loom.Message
		want string
	}{
		"results lead in call order": {
			[]loom.Message{user(loom.Text("q")), assistant(call("a", "f"), call("b", "g")), user(loom.Text("note"), result("b", "2"), result("a", "1"))},
			"u(t) a(c:a,c:b) u(r:a,r:b,t)",
		},
		"results gathered across messages": {
			[]loom.Message{assistant(call("a", "f"), call("b", "g")), user(result("b", "2")), user(result("a", "1")), user(loom.Text("next"))},
			"a(c:a,c:b) u(r:a,r:b) u(t)",
		},
		"orphan becomes text": {
			[]loom.Message{user(result("x", "lost")), assistant(loom.Text("ok"))},
			"u(t) a(t)",
		},
		"duplicate dropped": {
			[]loom.Message{assistant(call("a", "f")), user(result("a", "1")), user(result("a", "again"), loom.Text("q"))},
			"a(c:a) u(r:a) u(t)",
		},
		"unanswered call gets an error": {
			[]loom.Message{assistant(call("a", "f")), user(loom.Text("never mind"))},
			"a(c:a) u(e:a,t)",
		},
		"unanswered before next assistant": {
			[]loom.Message{assistant(call("a", "f")), assistant(loom.Text("hm"))},
			"a(c:a) u(e:a) a(t)",
		},
		"open calls at the end stay": {
			[]loom.Message{user(loom.Text("q")), assistant(call("a", "f"), call("b", "f")), user(result("a", "1"))},
			"u(t) a(c:a,c:b) u(r:a)",
		},
		"thinking-only assistant dropped": {
			[]loom.Message{assistant(call("a", "f")), assistant(loom.Part{Kind: loom.PartThinking, Text: "..."}), user(result("a", "1"))},
			"a(c:a) u(r:a)",
		},
		"empty call id is no call": {
			[]loom.Message{assistant(call("", "f")), user(result("", "x"))},
			"a(c:) u(t)",
		},
	}
	for name, c := range cases {
		got := loom.PairToolCalls(c.in)
		if tr := trace(got); tr != c.want {
			t.Errorf("%s: got %s, want %s", name, tr, c.want)
		}
	}
}

func TestPairToolCallsFillsNames(t *testing.T) {
	in := []loom.Message{assistant(call("a", "lookup")), user(result("a", "1"))}
	out := loom.PairToolCalls(in)
	if n := out[1].Parts[0].ToolResult.Name; n != "lookup" {
		t.Errorf("name = %q", n)
	}
	if in[1].Parts[0].ToolResult.Name != "" {
		t.Error("input modified")
	}
	out = loom.PairToolCalls([]loom.Message{assistant(call("a", "f")), user(loom.Text("x"))})
	if r := out[1].Parts[0].ToolResult; r.Content[0].Text != loom.InterruptedResult || r.Name != "f" {
		t.Errorf("synthetic result = %+v", r)
	}
	out = loom.PairToolCalls([]loom.Message{user(result("z", "data"))})
	if txt := out[0].Parts[0].Text; !strings.Contains(txt, "z") || !strings.Contains(txt, "data") {
		t.Errorf("orphan text = %q", txt)
	}
}
