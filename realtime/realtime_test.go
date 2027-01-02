package realtime

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"
)

func pcm(samples ...int16) []byte {
	out := make([]byte, 0, 2*len(samples))
	for _, s := range samples {
		out = binary.LittleEndian.AppendUint16(out, uint16(s))
	}
	return out
}

func samplesOf(b []byte) []int16 {
	out := make([]int16, len(b)/2)
	for i := range out {
		out[i] = int16(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return out
}

func decodeJSON(t *testing.T, b []byte) map[string]any {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("%s: %v", b, err)
	}
	return m
}

// path reads a member of nested objects.
func path(m map[string]any, keys ...string) any {
	var v any = m
	for _, k := range keys {
		o, ok := v.(map[string]any)
		if !ok {
			return nil
		}
		v = o[k]
	}
	return v
}

func kinds(evs []Event) string {
	var s []string
	for _, e := range evs {
		k := e.Kind.String()
		if (e.Kind == KindInputTranscript || e.Kind == KindOutputTranscript) && e.Final {
			k += "!"
		}
		s = append(s, k)
	}
	return strings.Join(s, " ")
}

func TestResamplerIdentity(t *testing.T) {
	r := NewResampler(16000, 16000)
	in := pcm(1, 2, 3)
	if got := r.Process(in); !bytes.Equal(got, in) {
		t.Fatalf("got %v", got)
	}
	// An odd chunk keeps its last byte for the next.
	if got := r.Process([]byte{4}); len(got) != 0 {
		t.Fatalf("odd: %v", got)
	}
	if got := samplesOf(r.Process([]byte{0})); len(got) != 1 || got[0] != 4 {
		t.Fatalf("joined: %v", got)
	}
}

func TestResamplerUp(t *testing.T) {
	r := NewResampler(16000, 24000)
	out := samplesOf(r.Process(pcm(0, 300, 600, 900)))
	// 0, 200, 400, 600, 800 so far; 1000 needs the next sample.
	want := []int16{0, 200, 400, 600, 800}
	if len(out) != len(want) {
		t.Fatalf("got %v", out)
	}
	for i := range want {
		if out[i] != want[i] {
			t.Fatalf("got %v, want %v", out, want)
		}
	}
	if r.Process(nil) != nil {
		t.Fatal("nothing in, something out")
	}
}

// The output does not depend on how the stream is cut.
func TestResamplerChunks(t *testing.T) {
	var stream []int16
	for i := range 997 {
		stream = append(stream, int16((i*37)%2000-1000))
	}
	raw := pcm(stream...)
	for _, rates := range [][2]int{{16000, 24000}, {24000, 16000}, {44100, 24000}, {8000, 24000}} {
		whole := NewResampler(rates[0], rates[1]).Process(raw)
		for _, size := range []int{1, 3, 7, 160, 641} {
			r := NewResampler(rates[0], rates[1])
			var got []byte
			for i := 0; i < len(raw); i += size {
				got = append(got, r.Process(raw[i:min(i+size, len(raw))])...)
			}
			if !bytes.Equal(got, whole) {
				t.Fatalf("%v by %d: %d bytes, whole %d", rates, size, len(got), len(whole))
			}
		}
		n := len(whole) / 2
		expect := len(stream) * rates[1] / rates[0]
		if n < expect-2 || n > expect+2 {
			t.Fatalf("%v: %d samples for %d", rates, n, len(stream))
		}
	}
}

func TestResamplerPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("no panic")
		}
	}()
	NewResampler(0, 1)
}

func TestLookup(t *testing.T) {
	for _, name := range []string{"gemini", "OpenAI", "qwen"} {
		d, ok := Lookup(name)
		if !ok || !strings.EqualFold(d.Name(), name) {
			t.Fatalf("%s: %v", name, d)
		}
	}
	if _, ok := Lookup("nope"); ok {
		t.Fatal("found nope")
	}
	if !Gemini.Capabilities().Resume || OpenAI.Capabilities().Resume || Qwen.Capabilities().InputRate != 16000 || OpenAI.Capabilities().InputRate != 24000 {
		t.Fatal("capabilities")
	}
}

func TestConfigChecks(t *testing.T) {
	for name, cfg := range map[string]Config{
		"no model":  {},
		"rate":      {Model: "m", InputRate: 1000},
		"tool name": {Model: "m", Tools: []Tool{{}}},
		"params":    {Model: "m", Tools: []Tool{{Name: "x", Parameters: json.RawMessage(`[]`)}}},
	} {
		for _, d := range Dialects() {
			if _, err := d.NewCodec(cfg); !errors.Is(err, ErrConfig) {
				t.Errorf("%s %s: %v", d.Name(), name, err)
			}
		}
	}
}

func TestEndpoints(t *testing.T) {
	for _, d := range Dialects() {
		if _, _, err := d.Endpoint(Endpoint{Model: "m"}); !errors.Is(err, ErrConfig) {
			t.Errorf("%s without a key: %v", d.Name(), err)
		}
	}
	u, h, err := Gemini.Endpoint(Endpoint{APIKey: "k", Model: "m"})
	if err != nil || u != GeminiURL || h.Get("X-Goog-Api-Key") != "k" {
		t.Fatalf("gemini %s %v %v", u, h, err)
	}
	if u, _, _ := Gemini.Endpoint(Endpoint{APIKey: "k", BaseURL: "ws://x"}); u != "ws://x" {
		t.Fatalf("gemini base %s", u)
	}
	u, h, err = OpenAI.Endpoint(Endpoint{APIKey: "k", Model: "gpt-realtime"})
	if err != nil || u != OpenAIURL+"?model=gpt-realtime" || h.Get("Authorization") != "Bearer k" {
		t.Fatalf("openai %s %v %v", u, h, err)
	}
	u, _, err = Qwen.Endpoint(Endpoint{APIKey: "k", Model: "qwen3-omni"})
	if err != nil || u != QwenURL+"?model=qwen3-omni" {
		t.Fatalf("qwen %s %v", u, err)
	}
	if _, _, err := Qwen.Endpoint(Endpoint{APIKey: "k"}); !errors.Is(err, ErrConfig) {
		t.Fatalf("qwen without a model: %v", err)
	}
	if _, _, err := Qwen.Endpoint(Endpoint{APIKey: "k", Model: "m", BaseURL: "://bad"}); !errors.Is(err, ErrConfig) {
		t.Fatalf("bad base: %v", err)
	}
}

func TestUsage(t *testing.T) {
	u := Usage{InputText: 1, InputAudio: 2, InputCached: 3, OutputText: 4, OutputAudio: 5}
	if s := u.Add(u); s.Total() != 30 || s.IsZero() || !(Usage{}).IsZero() {
		t.Fatalf("%+v", s)
	}
	if EventKind(99).String() != "EventKind(99)" || KindAudio.String() != "audio" {
		t.Fatal("names")
	}
	if (&Error{Message: "m"}).Error() != "realtime: m" || (&Error{Code: "c", Message: "m"}).Error() != "realtime: c: m" {
		t.Fatal("error text")
	}
}

var tools = []Tool{
	{Name: "end_call", Description: "hang up"},
	{Name: "add_task", Description: "add", Parameters: json.RawMessage(`{"type":"object","properties":{"title":{"type":"string"}},"required":["title"]}`)},
}

func TestGeminiSetup(t *testing.T) {
	c, err := Gemini.NewCodec(Config{Model: "gemini-live-2.5-flash", Voice: "Kore", Language: "zh-CN", Instructions: "be brief",
		Tools: tools, Resume: "h1", CompressionTrigger: 20000, CompressionTarget: 10000})
	if err != nil {
		t.Fatal(err)
	}
	msgs, err := c.Setup()
	if err != nil || len(msgs) != 1 {
		t.Fatal(msgs, err)
	}
	m := decodeJSON(t, msgs[0])
	if path(m, "setup", "model") != "models/gemini-live-2.5-flash" || path(m, "setup", "sessionResumption", "handle") != "h1" ||
		path(m, "setup", "generationConfig", "speechConfig", "voiceConfig", "prebuiltVoiceConfig", "voiceName") != "Kore" ||
		path(m, "setup", "generationConfig", "speechConfig", "languageCode") != "zh-CN" ||
		path(m, "setup", "contextWindowCompression", "slidingWindow", "targetTokens") != 10000.0 {
		t.Fatalf("%s", msgs[0])
	}
	fns := path(m, "setup", "tools").([]any)[0].(map[string]any)["functionDeclarations"].([]any)
	if len(fns) != 2 || fns[1].(map[string]any)["parameters"] == nil {
		t.Fatalf("tools %v", fns)
	}
	// Without a target, the default window; without a resume handle, an
	// empty resumption that asks for handles.
	c, _ = Gemini.NewCodec(Config{Model: "models/x", CompressionTrigger: 1})
	msgs, _ = c.Setup()
	m = decodeJSON(t, msgs[0])
	if path(m, "setup", "model") != "models/x" || path(m, "setup", "sessionResumption") == nil || path(m, "setup", "contextWindowCompression", "slidingWindow") == nil {
		t.Fatalf("%s", msgs[0])
	}
}

func TestGeminiEncode(t *testing.T) {
	c, _ := Gemini.NewCodec(Config{Model: "m", InputRate: 24000})
	msgs, _ := c.Audio(pcm(1, 2))
	m := decodeJSON(t, msgs[0])
	if path(m, "realtimeInput", "audio", "mimeType") != "audio/pcm;rate=24000" {
		t.Fatalf("%s", msgs[0])
	}
	if msgs, _ := c.Audio(nil); msgs != nil {
		t.Fatal("empty audio sent")
	}
	msgs, _ = c.AudioEnd()
	if path(decodeJSON(t, msgs[0]), "realtimeInput", "audioStreamEnd") != true {
		t.Fatalf("%s", msgs[0])
	}
	msgs, _ = c.Prompt("say hi")
	m = decodeJSON(t, msgs[0])
	if path(m, "clientContent", "turnComplete") != true {
		t.Fatalf("%s", msgs[0])
	}
	call := ToolCall{ID: "c1", Name: "add_task"}
	for out, want := range map[string]string{
		`{"ok":true}`: `{"ok":true}`, `[1]`: `{"output":[1]}`, `not json`: `{"output":"not json"}`,
	} {
		msgs, _ = c.ToolResult(call, json.RawMessage(out), true)
		r := path(decodeJSON(t, msgs[0]), "toolResponse", "functionResponses").([]any)[0].(map[string]any)
		got, _ := json.Marshal(r["response"])
		if r["id"] != "c1" || string(got) != want {
			t.Fatalf("%s: %s", out, got)
		}
	}
}

func b64(b []byte) string { return base64.StdEncoding.EncodeToString(b) }

func TestGeminiDecode(t *testing.T) {
	c, _ := Gemini.NewCodec(Config{Model: "m"})
	var all []Event
	for _, msg := range []string{
		`{"setupComplete":{}}`,
		`{"setupComplete":{}}`,
		`{"serverContent":{"inputTranscription":{"text":"你好"}}}`,
		`{"serverContent":{"inputTranscription":{"text":"吗"}}}`,
		`{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"` + b64(pcm(1, 2)) + `"}},{"text":"x"}]}}}`,
		`{"serverContent":{"outputTranscription":{"text":"在"}}}`,
		`{"serverContent":{"outputTranscription":{"text":"的"}}}`,
		`{"usageMetadata":{"promptTokenCount":100,"cachedContentTokenCount":10,"responseTokenCount":50,
			"promptTokensDetails":[{"modality":"TEXT","tokenCount":60},{"modality":"AUDIO","tokenCount":40}],
			"cacheTokensDetails":[{"modality":"TEXT","tokenCount":10}],
			"responseTokensDetails":[{"modality":"AUDIO","tokenCount":45}]},
		  "serverContent":{"turnComplete":true}}`,
		`{"toolCall":{"functionCalls":[{"id":"f1","name":"end_call","args":{"reason":"bye"}},{"id":"f2","name":"x"}]}}`,
		`{"toolCallCancellation":{"ids":["f2"]}}`,
		`{"serverContent":{"interrupted":true}}`,
		`{"sessionResumptionUpdate":{"newHandle":"h2","resumable":true}}`,
		`{"sessionResumptionUpdate":{"resumable":false}}`,
		`{"goAway":{"timeLeft":"9.5s"}}`,
		`{"error":{"code":429,"message":"quota"}}`,
	} {
		evs, err := c.Decode([]byte(msg))
		if err != nil {
			t.Fatal(msg, err)
		}
		all = append(all, evs...)
	}
	want := "ready input_transcript input_transcript input_transcript! audio output_transcript output_transcript output_transcript! usage turn_done " +
		"tool_call tool_call tool_cancel interrupted resumption resumption go_away error"
	if got := kinds(all); got != want {
		t.Fatalf("got  %s\nwant %s", got, want)
	}
	for _, e := range all {
		switch {
		case e.Kind == KindInputTranscript && e.Final && e.Text != "你好吗":
			t.Errorf("input %q", e.Text)
		case e.Kind == KindOutputTranscript && e.Final && e.Text != "在的":
			t.Errorf("output %q", e.Text)
		case e.Kind == KindAudio && (e.Rate != 24000 || len(e.Audio) != 4):
			t.Errorf("audio %+v", e)
		case e.Kind == KindUsage && e.Usage != (Usage{InputText: 50, InputAudio: 40, InputCached: 10, OutputText: 5, OutputAudio: 45}):
			t.Errorf("usage %+v", e.Usage)
		case e.Kind == KindToolCall && e.Call.ID == "f2" && string(e.Call.Arguments) != "{}":
			t.Errorf("args %s", e.Call.Arguments)
		case e.Kind == KindGoAway && e.TimeLeft != 9500*time.Millisecond:
			t.Errorf("go away %v", e.TimeLeft)
		case e.Kind == KindError && (e.Err.Code != "429" || e.Err.Message != "quota"):
			t.Errorf("error %+v", e.Err)
		case e.Kind == KindResumption && e.Handle == "" && e.Resumable:
			t.Errorf("resumable without a handle")
		}
	}
	if _, err := c.Decode([]byte(`nope`)); err == nil {
		t.Fatal("decoded garbage")
	}
	if _, err := c.Decode([]byte(`{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm","data":"!!"}}]}}}`)); err == nil {
		t.Fatal("decoded bad audio")
	}
	if rateOf("audio/pcm") != 24000 || rateOf("audio/pcm;rate=16000") != 16000 || parseDuration("x") != 0 {
		t.Fatal("helpers")
	}
	evs, _ := c.Decode([]byte(`{"error":{"status":"UNAVAILABLE","message":"m"}}`))
	if evs[0].Err.Code != "UNAVAILABLE" {
		t.Fatalf("%+v", evs[0].Err)
	}
}

func TestOpenAISetup(t *testing.T) {
	c, _ := OpenAI.NewCodec(Config{Model: "gpt-realtime", Voice: "marin", Language: "zh-CN", Instructions: "hi", Tools: tools})
	msgs, err := c.Setup()
	if err != nil {
		t.Fatal(err)
	}
	m := decodeJSON(t, msgs[0])
	if m["type"] != "session.update" || path(m, "session", "type") != "realtime" || path(m, "session", "audio", "output", "voice") != "marin" ||
		path(m, "session", "audio", "input", "transcription", "language") != "zh" ||
		path(m, "session", "audio", "input", "transcription", "model") != DefaultTranscriptionModel ||
		path(m, "session", "instructions") != "hi" || len(path(m, "session", "tools").([]any)) != 2 {
		t.Fatalf("%s", msgs[0])
	}
	if p := path(m, "session", "tools").([]any)[0].(map[string]any)["parameters"]; p == nil {
		t.Fatal("a tool without parameters takes an empty object")
	}
	q, _ := Qwen.NewCodec(Config{Model: "qwen3.8-omni-flash-realtime", Voice: "Tina"})
	msgs, _ = q.Setup()
	m = decodeJSON(t, msgs[0])
	if path(m, "session", "voice") != "Tina" || path(m, "session", "input_audio_format") != "pcm16" || path(m, "session", "type") != nil {
		t.Fatalf("%s", msgs[0])
	}
}

func TestOpenAIEncode(t *testing.T) {
	c, _ := OpenAI.NewCodec(Config{Model: "m"})
	// 16 kHz in, 24 kHz out.
	msgs, _ := c.Audio(pcm(0, 300, 600, 900))
	m := decodeJSON(t, msgs[0])
	raw, _ := base64.StdEncoding.DecodeString(m["audio"].(string))
	if m["type"] != "input_audio_buffer.append" || len(raw) != 10 {
		t.Fatalf("%s", msgs[0])
	}
	if msgs, _ := c.Audio([]byte{1}); msgs != nil {
		t.Fatal("half a sample sent")
	}
	if msgs, _ := c.AudioEnd(); msgs != nil {
		t.Fatal("audio end sent")
	}
	q, _ := Qwen.NewCodec(Config{Model: "m"})
	msgs, _ = q.Audio(pcm(1, 2, 3))
	raw, _ = base64.StdEncoding.DecodeString(decodeJSON(t, msgs[0])["audio"].(string))
	if len(raw) != 6 {
		t.Fatal("qwen resampled 16 kHz")
	}
	// A muted caller's turn ends in silence, at the rate Qwen takes.
	q, _ = Qwen.NewCodec(Config{Model: "m", InputRate: 48000})
	msgs, _ = q.AudioEnd()
	raw, _ = base64.StdEncoding.DecodeString(decodeJSON(t, msgs[0])["audio"].(string))
	if want := 2 * qwenSilence * 16000; len(raw) < want-4 || len(raw) > want+4 || len(bytes.Trim(raw, "\x00")) != 0 {
		t.Fatalf("%d bytes of silence", len(raw))
	}
	if msgs, _ = c.Text("hello", true); len(msgs) != 2 || decodeJSON(t, msgs[1])["type"] != "response.create" {
		t.Fatalf("%q", msgs)
	}
	if msgs, _ = c.Text("hello", false); len(msgs) != 1 {
		t.Fatalf("%q", msgs)
	}
	msgs, _ = c.Prompt("greet")
	if path(decodeJSON(t, msgs[0]), "response", "instructions") != "greet" {
		t.Fatalf("%s", msgs[0])
	}
	msgs, _ = c.ToolResult(ToolCall{ID: "c"}, json.RawMessage(`{"ok":true}`), false)
	if len(msgs) != 1 || path(decodeJSON(t, msgs[0]), "item", "output") != `{"ok":true}` {
		t.Fatalf("%q", msgs)
	}
	msgs, _ = c.ToolResult(ToolCall{ID: "c"}, json.RawMessage(`bad`), true)
	if len(msgs) != 2 || path(decodeJSON(t, msgs[0]), "item", "output") != `"bad"` {
		t.Fatalf("%q", msgs)
	}
}

func TestOpenAIDecode(t *testing.T) {
	for _, d := range []Dialect{OpenAI, Qwen} {
		c, _ := d.NewCodec(Config{Model: "m"})
		var all []Event
		for _, msg := range []string{
			`{"type":"session.created"}`,
			`{"type":"session.updated"}`,
			`{"type":"session.updated"}`,
			`{"type":"input_audio_buffer.speech_started"}`,
			`{"type":"conversation.item.input_audio_transcription.delta","delta":"你"}`,
			`{"type":"conversation.item.input_audio_transcription.completed","transcript":""}`,
			`{"type":"response.created"}`,
			`{"type":"response.output_audio.delta","delta":"` + b64(pcm(1)) + `"}`,
			`{"type":"response.audio.delta","delta":""}`,
			`{"type":"response.audio_transcript.delta","delta":"好"}`,
			`{"type":"response.output_audio_transcript.done","transcript":""}`,
			`{"type":"response.function_call_arguments.done","call_id":"c1","name":"end_call","arguments":"{\"reason\":\"bye\"}"}`,
			`{"type":"response.done","response":{"usage":{"input_tokens":30,"output_tokens":20,
				"input_token_details":{"text_tokens":10,"audio_tokens":20,"cached_tokens":15},
				"output_token_details":{"text_tokens":5,"audio_tokens":15}}}}`,
			`{"type":"response.done","response":{"usage":{"input_tokens":7,"output_tokens":3}}}`,
			`{"type":"response.done"}`,
			`{"type":"error","error":{"type":"invalid_request_error","message":"bad"}}`,
			`{"type":"error"}`,
		} {
			evs, err := c.Decode([]byte(msg))
			if err != nil {
				t.Fatal(msg, err)
			}
			all = append(all, evs...)
		}
		want := "ready interrupted input_transcript input_transcript! audio output_transcript output_transcript! tool_call usage turn_done usage turn_done turn_done error error"
		if got := kinds(all); got != want {
			t.Fatalf("%s:\ngot  %s\nwant %s", d.Name(), got, want)
		}
		var usages []Usage
		for _, e := range all {
			switch e.Kind {
			case KindUsage:
				usages = append(usages, e.Usage)
			case KindToolCall:
				if string(e.Call.Arguments) != `{"reason":"bye"}` {
					t.Errorf("args %s", e.Call.Arguments)
				}
			case KindInputTranscript:
				if e.Final && e.Text != "你" {
					t.Errorf("input %q", e.Text)
				}
			case KindError:
				if e.Err.Message == "bad" && e.Err.Code != "invalid_request_error" {
					t.Errorf("error %+v", e.Err)
				}
			}
		}
		if usages[0] != (Usage{InputAudio: 15, InputCached: 15, OutputText: 5, OutputAudio: 15}) || usages[1] != (Usage{InputText: 7, OutputText: 3}) {
			t.Fatalf("%s usage %+v", d.Name(), usages)
		}
		if _, err := c.Decode([]byte(`{`)); err == nil {
			t.Fatal("decoded garbage")
		}
		if _, err := c.Decode([]byte(`{"type":"response.audio.delta","delta":"!!"}`)); err == nil {
			t.Fatal("decoded bad audio")
		}
	}
}

// A call of qwen3.8-omni-flash-realtime, in the order its events come: the
// user asks for something, the model calls a tool and then says so, and the
// user speaks over it.
func TestQwenCall(t *testing.T) {
	c, _ := Qwen.NewCodec(Config{Model: "qwen3.8-omni-flash-realtime"})
	audio := `{"type":"response.audio.delta","delta":"` + b64(pcm(1, 2)) + `"}`
	var got []Event
	play := func(want string, msgs ...string) {
		t.Helper()
		got = nil
		for _, msg := range msgs {
			evs, err := c.Decode([]byte(msg))
			if err != nil {
				t.Fatal(msg, err)
			}
			got = append(got, evs...)
		}
		if s := kinds(got); s != want {
			t.Fatalf("got  %s\nwant %s", s, want)
		}
	}
	play("ready", `{"type":"session.created"}`, `{"type":"session.updated"}`)
	play("interrupted input_transcript input_transcript input_transcript!",
		`{"type":"input_audio_buffer.speech_started"}`,
		`{"type":"conversation.item.created"}`,
		`{"type":"conversation.item.input_audio_transcription.delta","delta":"明天"}`,
		`{"type":"conversation.item.input_audio_transcription.delta","delta":"开会"}`,
		`{"type":"input_audio_buffer.speech_stopped"}`,
		`{"type":"input_audio_buffer.committed"}`,
		`{"type":"conversation.item.input_audio_transcription.completed","transcript":"明天开会。"}`)
	if got[3].Text != "明天开会。" {
		t.Errorf("transcript %q", got[3].Text)
	}
	play("tool_call usage turn_done",
		`{"type":"response.created","response":{"id":"resp_1"}}`,
		`{"type":"response.output_item.added"}`,
		`{"type":"response.function_call_arguments.delta","delta":"{\"title\":"}`,
		`{"type":"response.function_call_arguments.done","call_id":"call_1","name":"create_task","arguments":"{\"title\":\"开会\"}"}`,
		`{"type":"response.output_item.done"}`,
		`{"type":"response.done","response":{"id":"resp_1","status":"completed","usage":{"total_tokens":1221,"input_tokens":1162,"output_tokens":59,
			"input_tokens_details":{"text_tokens":1113,"audio_tokens":49},"output_tokens_details":{"text_tokens":12,"audio_tokens":47}}}}`)
	if call := got[0].Call; call.ID != "call_1" || call.Name != "create_task" || string(call.Arguments) != `{"title":"开会"}` {
		t.Errorf("call %+v", call)
	}
	if got[1].Usage != (Usage{InputText: 1113, InputAudio: 49, OutputText: 12, OutputAudio: 47}) {
		t.Errorf("usage %+v", got[1].Usage)
	}
	play("output_transcript audio output_transcript! turn_done",
		`{"type":"response.created","response":{"id":"resp_2"}}`,
		`{"type":"response.content_part.added"}`,
		`{"type":"response.audio_transcript.delta","delta":"记好了"}`,
		audio,
		`{"type":"response.audio_transcript.done","transcript":"记好了"}`,
		`{"type":"response.audio.done"}`,
		`{"type":"response.done","response":{"id":"resp_2","status":"completed"}}`)
	// What is left of a response that the user spoke over is not heard; the
	// next one is.
	play("audio interrupted turn_done audio",
		`{"type":"response.created","response":{"id":"resp_3"}}`, audio,
		`{"type":"input_audio_buffer.speech_started"}`, audio, audio,
		`{"type":"response.done","response":{"id":"resp_3","status":"cancelled"}}`,
		`{"type":"response.created","response":{"id":"resp_4"}}`, audio)
}

func TestArguments(t *testing.T) {
	for in, want := range map[string]string{"": "{}", "null": "{}", `{"a":1}`: `{"a":1}`, `[1]`: `{"_raw":"[1]"}`} {
		if got := string(arguments([]byte(in))); got != want {
			t.Errorf("%q: %s", in, got)
		}
	}
	if language("zh_Hans-CN") != "zh" {
		t.Fatal("language")
	}
}

// The usage of an interrupted turn is reported at the interruption, so the
// next turn's reports do not replace it.
func TestGeminiInterruptedUsage(t *testing.T) {
	c, _ := Gemini.NewCodec(Config{Model: "m"})
	var all []Event
	for _, msg := range []string{
		`{"serverContent":{"modelTurn":{"parts":[{"text":"x"}]}},"usageMetadata":{"promptTokenCount":10,"responseTokenCount":4}}`,
		`{"serverContent":{"interrupted":true}}`,
		`{"serverContent":{"modelTurn":{"parts":[{"text":"y"}]}},"usageMetadata":{"promptTokenCount":20,"responseTokenCount":2}}`,
		`{"serverContent":{"turnComplete":true}}`,
	} {
		evs, err := c.Decode([]byte(msg))
		if err != nil {
			t.Fatal(msg, err)
		}
		all = append(all, evs...)
	}
	if got, want := kinds(all), "usage interrupted usage turn_done"; got != want {
		t.Fatalf("got  %s\nwant %s", got, want)
	}
	if all[0].Usage != (Usage{InputText: 10, OutputText: 4}) || all[2].Usage != (Usage{InputText: 20, OutputText: 2}) {
		t.Fatalf("usage %+v %+v", all[0].Usage, all[2].Usage)
	}
}

// Inconsistent upstream counts never yield negative usage.
func TestOpenAIUsageNotNegative(t *testing.T) {
	c, _ := OpenAI.NewCodec(Config{Model: "m"})
	evs, err := c.Decode([]byte(`{"type":"response.done","response":{"usage":{"input_tokens":5,"output_tokens":1,
		"input_token_details":{"text_tokens":2,"audio_tokens":1,"cached_tokens":9}}}}`))
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range evs {
		if e.Kind == KindUsage && (e.Usage.InputAudio < 0 || e.Usage.InputText < 0) {
			t.Fatalf("negative usage %+v", e.Usage)
		}
	}
}

func TestIsObject(t *testing.T) {
	for raw, want := range map[string]bool{
		`{}`: true, ` {"a":1} `: true, `{"a":1,"a":2}`: true, `null`: false, `[]`: false, `{`: false, ``: false, `"x"`: false,
	} {
		if got := isObject(json.RawMessage(raw)); got != want {
			t.Errorf("isObject(%q) = %v", raw, got)
		}
	}
}
