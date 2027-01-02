package realtime

import (
	"bufio"
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"
)

// liveStream plays the provider: it makes its messages, decodes them and
// keeps the events.
type liveStream struct {
	t     *testing.T
	c     Codec
	evs   []Event
	heard int // the samples of KindAudio
}

func newLive(t *testing.T) *liveStream {
	t.Helper()
	c, err := QwenLive.NewCodec(Config{Model: "qwen-audio-4-live"})
	if err != nil {
		t.Fatal(err)
	}
	s := &liveStream{t: t, c: c}
	s.msg(`{"type":"session.created","session":{}}`)
	s.msg(`{"type":"session.updated","session":{}}`)
	s.want("ready")
	return s
}

func (s *liveStream) msg(m string) []Event {
	s.t.Helper()
	evs, err := s.c.Decode([]byte(m))
	if err != nil {
		s.t.Fatalf("%s: %v", m, err)
	}
	for _, e := range evs {
		if e.Kind == KindAudio {
			s.heard += len(e.Audio) / 2
			if e.Rate != outputRate {
				s.t.Errorf("audio at %d Hz", e.Rate)
			}
		}
	}
	s.evs = append(s.evs, evs...)
	return evs
}

// peaks makes a frame of 20 ms for each peak.
func peaks(ps ...int) string {
	var samples []int16
	for _, p := range ps {
		for i := range outputRate / 50 {
			v := p
			if i%2 == 1 {
				v = -p
			}
			samples = append(samples, int16(v))
		}
	}
	return fmt.Sprintf(`{"type":"session.output_audio.delta","delta":%q}`, b64(pcm(samples...)))
}

// frames streams ms of audio in frames of 160 ms, at the peak.
func (s *liveStream) frames(ms, peak int) {
	s.t.Helper()
	for ; ms > 0; ms -= 160 {
		s.msg(peaks(peak, peak, peak, peak, peak, peak, peak, peak))
	}
}

func (s *liveStream) silence(ms int) { s.t.Helper(); s.frames(ms, 3) }
func (s *liveStream) speech(ms int)  { s.t.Helper(); s.frames(ms, 4000) }

func (s *liveStream) says(start int, words ...string) {
	s.t.Helper()
	for _, w := range words {
		s.msg(fmt.Sprintf(`{"type":"session.output_transcript.delta","delta":%q,"start_ms":%d,"end_ms":%d}`, w, start, start+50))
	}
}

func (s *liveStream) hears(start int, text string) {
	s.t.Helper()
	s.msg(fmt.Sprintf(`{"type":"session.input_transcript.delta","delta":%q,"start_ms":%d,"end_ms":%d}`, text, start, start+2000))
}

func (s *liveStream) calls(id, name, args string) {
	s.t.Helper()
	for _, kind := range []string{"added", "done"} {
		s.msg(fmt.Sprintf(`{"type":"session.event","event":{"type":"response.output_item.%s","item":{"type":"function_call","name":%q,"call_id":%q,"arguments":%q}}}`,
			kind, name, id, args))
	}
}

// story writes the events with what they say, and audio once however long.
func story(evs []Event) []string {
	var out []string
	for _, e := range evs {
		s := e.Kind.String()
		switch e.Kind {
		case KindAudio:
			if len(out) > 0 && out[len(out)-1] == s {
				continue
			}
		case KindInputTranscript, KindOutputTranscript:
			if !e.Final {
				continue
			}
			s = map[EventKind]string{KindInputTranscript: "user: ", KindOutputTranscript: "model: "}[e.Kind] + e.Text
		case KindToolCall:
			s += " " + e.Call.Name + string(e.Call.Arguments)
		case KindUsage:
			continue
		}
		out = append(out, s)
	}
	return out
}

// want checks the story since the last want.
func (s *liveStream) want(lines ...string) {
	s.t.Helper()
	got := story(s.evs)
	if !reflect.DeepEqual(got, lines) && len(got)+len(lines) > 0 {
		s.t.Errorf("got\n\t%s\nwant\n\t%s", strings.Join(got, "\n\t"), strings.Join(lines, "\n\t"))
	}
	s.evs = nil
}

func TestQwenLiveGreeting(t *testing.T) {
	s := newLive(t)
	s.says(1296, "主人")
	s.silence(320)
	s.want()
	s.speech(800)
	s.says(1296, "，你好")
	s.silence(480) // a pause
	s.want("audio")
	s.speech(160)
	s.silence(480)
	s.want("audio")
	s.silence(160)
	s.want("audio", "model: 主人，你好", "turn_done")
	// From the frame before the onset to the end of the turn.
	if want := (160 + 800 + 480 + 160 + 640) * 24; s.heard != want {
		t.Errorf("%d samples heard, want %d", s.heard, want)
	}
	s.silence(3000)
	s.want()
}

// A question whose transcript comes after the words of the answer began, a
// tool that takes its time and the reply to its result.
func TestQwenLiveSlowTool(t *testing.T) {
	s := newLive(t)
	s.silence(6000)
	s.says(7000, "好", "，")
	s.silence(320)
	s.says(7000, "我来记")
	s.hears(1700, "明天买牛奶。")
	s.speech(480)
	s.calls("call_1", "create_task", `{"title":"买牛奶"}`)
	s.says(7000, "一下。")
	s.speech(640)
	s.silence(640)
	s.want("audio", "user: 明天买牛奶。", "audio", "tool_call create_task"+`{"title":"买牛奶"}`, "audio", "model: 好，我来记一下。", "turn_done")
	s.silence(6000)
	s.want()
	s.says(15000, "记好了。")
	s.silence(320)
	s.speech(640)
	s.silence(640)
	s.want("audio", "model: 记好了。", "turn_done")
}

// The words wait for what the caller said, and no longer than the codec
// says, also when nothing comes.
func TestQwenLiveOrder(t *testing.T) {
	s := newLive(t)
	s.silence(2000)
	s.says(3000, "好")
	s.silence(480)
	s.hears(1000, "挂断。")
	if kinds(s.evs) != "input_transcript" {
		t.Errorf("got %s", kinds(s.evs))
	}
	s.silence(160)
	if got := kinds(s.evs); got != "input_transcript input_transcript! output_transcript" {
		t.Errorf("got %s", got)
	}
	s.silence(960)
	s.want("user: 挂断。", "model: 好", "turn_done")

	// Later than the words: closed at once, still before the whole answer.
	s.says(9000, "一加一")
	s.silence(640)
	s.hears(7000, "一加一等于几？")
	s.says(9000, "等于二。")
	s.speech(800)
	s.silence(640)
	s.want("user: 一加一等于几？", "audio", "model: 一加一等于二。", "turn_done")

	// Without an answer, and in two parts.
	s.hears(20000, "嗯，")
	s.silence(640)
	s.hears(20000, "我想想")
	s.silence(640)
	s.want()
	s.silence(160)
	s.want("user: 嗯，我想想")
	s.hears(30000, "第一句")
	s.hears(33000, "第二句")
	s.want("user: 第一句")
}

// The caller speaks over the model, which stops and answers anew.
func TestQwenLiveInterruption(t *testing.T) {
	s := newLive(t)
	s.says(1000, "先做", "背景调研")
	s.silence(320)
	s.speech(1600)
	s.says(1000, "，了解")
	s.silence(640)
	s.says(5000, "好，改成后天。")
	s.hears(2500, "等一下，改成后天。")
	s.silence(320)
	s.speech(640)
	s.silence(640)
	s.want("audio", "model: 先做背景调研，了解", "user: 等一下，改成后天。", "audio", "model: 好，改成后天。", "turn_done")
	// It breaks off with a silence, and then goes on.
	s.says(9000, "还有")
	s.silence(320)
	s.speech(320)
	s.silence(640)
	s.want("audio", "model: 还有", "turn_done")
}

// A goodbye is heard to its end with the call in the middle of it, and the
// words known to come keep its turn open.
func TestQwenLiveGoodbye(t *testing.T) {
	s := newLive(t)
	s.says(5600, "好，再见，")
	s.hears(1700, "挂电话吧。")
	s.silence(320)
	s.speech(480)
	s.calls("call_1", endCall, `{"reason":"bye"}`)
	s.speech(480)
	s.silence(480)
	s.says(8000, "那我挂了。")
	s.silence(320)
	s.want("audio", "user: 挂电话吧。", "audio", "tool_call end_call"+`{"reason":"bye"}`, "audio")
	s.speech(480)
	s.silence(640)
	s.want("audio", "model: 好，再见，", "audio", "model: 那我挂了。", "turn_done")

	// A call without a word is a turn too.
	s.calls("call_2", endCall, "")
	s.silence(960)
	s.want("tool_call end_call{}")
	s.silence(160)
	s.want("turn_done")
	// The same call again is not run again.
	s.calls("call_2", endCall, "")
	s.silence(1000)
	s.want()
}

// endCall is a name for a tool.
const endCall = "end_call"

// An hour of silence reports its time alone and keeps one frame; calls and
// words are not kept either.
func TestQwenLiveSilence(t *testing.T) {
	s := newLive(t)
	// Not through JSON, which takes the race detector half a minute.
	c, usage := s.c.(*qwenLiveCodec), 0
	frame := make([]byte, 2*160*outputRate/1000)
	frame[100], frame[7000] = 10, 17
	for i := range 3600 * 1000 / 160 {
		for _, e := range c.audio(frame) {
			t.Fatalf("%v of silence", e.Kind)
		}
		if i%31 == 0 {
			usage += 5
			s.msg(fmt.Sprintf(`{"type":"session.usage.updated","usage":{"seconds":%d,"active_seconds":%d,"paused_seconds":0}}`, usage+7, usage))
		}
	}
	var total Usage
	for _, e := range s.evs {
		total = total.Add(e.Usage)
	}
	if want := (Usage{Billed: time.Duration(usage) * time.Second}); total != want || total.IsZero() || total.Total() != 0 {
		t.Errorf("usage %+v, want %+v", total, want)
	}
	s.evs = nil
	for i := range 10000 {
		s.calls(fmt.Sprint("call_", i), "f", "")
		s.says(i, "嗯")
	}
	if len(c.held) > liveMaxHeld || len(c.calls) > liveCalls || cap(c.held) > 4*liveMaxHeld || cap(c.calls) > 4*liveCalls {
		t.Errorf("%d words and %d calls kept", len(c.held), len(c.calls))
	}
	s.evs = nil
	// It is as quick as in the first minute.
	s.silence(1700)
	s.evs = nil
	s.says(1e7, "好")
	s.silence(480)
	s.speech(160)
	if got := kinds(s.evs); got != "output_transcript audio audio" {
		t.Errorf("got %s", got)
	}
}

func TestQwenLiveClosed(t *testing.T) {
	s := newLive(t)
	s.msg(`{"type":"session.usage.updated","usage":{"seconds":3.0,"active_seconds":3.0}}`)
	s.hears(500, "你好")
	s.says(1000, "你", "好")
	s.speech(320)
	s.says(1000, "呀")
	s.msg(`{"type":"session.usage.updated","usage":{"seconds":2}}`) // never backwards
	s.evs = nil
	evs := s.msg(`{"type":"session.closed","reason":"expired","usage":{"seconds":5.0014,"active_seconds":5.0014}}`)
	s.want("user: 你好", "model: 你好呀", "turn_done", "go_away")
	for _, e := range evs {
		if e.Kind == KindUsage && e.Usage != (Usage{Billed: 2001 * time.Millisecond}) {
			t.Errorf("usage %+v", e.Usage)
		}
		if e.Kind == KindGoAway && e.TimeLeft != 0 {
			t.Errorf("%v left", e.TimeLeft)
		}
	}
	if got := kinds(evs[len(evs)-3:]); got != "output_transcript! turn_done go_away" {
		t.Errorf("ends in %s", got)
	}
	s = newLive(t)
	s.msg(`{"type":"session.closed","reason":"error"}`)
	s.want("go_away")
}

func TestQwenLiveErrors(t *testing.T) {
	s := newLive(t)
	s.msg(`{"type":"error","error":{"type":"invalid_request_error","code":"invalid_event_state","message":"no"}}`)
	if e := s.evs[0].Err; e.Code != "invalid_event_state" || e.Message != "no" {
		t.Errorf("error %+v", e)
	}
	s.msg(`{"type":"error","error":{"type":"server_error"}}`)
	if e := s.evs[1].Err; e.Code != "server_error" {
		t.Errorf("error %+v", e)
	}
	s.msg(`{"type":"error"}`)
	s.want("error", "error", "error")
	for _, m := range []string{
		`{"type":"session.paused"}`, `{"type":"session.resumed"}`, `{"type":"session.input_audio.muted"}`, `{"type":"session.input_audio.unmuted"}`,
		`{"type":"session.commentary.appended","start_ms":1,"end_ms":1}`, `{"type":"response.event","event":{"type":"response.output_item.done","item":{"type":"function_call","call_id":"x"}}}`,
		`{"type":"session.event"}`, `{"type":"session.event","event":{"type":"response.output_item.done","item":{"type":"message"}}}`,
		`{"type":"session.usage.updated"}`, `{"type":"session.output_audio.delta","delta":""}`, `{"type":"session.updated"}`,
		`{"type":"session.output_transcript.delta","delta":""}`, `{"type":"session.input_transcript.delta","delta":""}`, `{"type":"new"}`,
	} {
		s.msg(m)
	}
	s.want()
	for _, m := range []string{`{`, `{"type":"session.output_audio.delta","delta":"*"}`} {
		if _, err := s.c.Decode([]byte(m)); err == nil {
			t.Errorf("%s decoded", m)
		}
	}
}

func TestQwenLiveEncode(t *testing.T) {
	tools := []Tool{{Name: "create_task", Parameters: json.RawMessage(`{"type":"object"}`)}, {Name: "end_call"}}
	c, err := QwenLive.NewCodec(Config{Model: "qwen-audio-4-live", Voice: "zhixia", Instructions: "简短", Tools: tools, Language: "zh-CN"})
	if err != nil {
		t.Fatal(err)
	}
	one := func(msgs [][]byte, err error) map[string]any {
		t.Helper()
		if err != nil || len(msgs) != 1 {
			t.Fatalf("%q, %v", msgs, err)
		}
		return decodeJSON(t, msgs[0])
	}
	m := one(c.Setup())
	if m["type"] != "session.update" || m["event_id"] == nil || path(m, "session", "voice") != "zhixia" || path(m, "session", "instructions") != "简短" ||
		path(m, "session", "delegation", "type") != "none" || path(m, "session", "model") != nil || path(m, "session", "turn_detection") != nil {
		t.Errorf("setup %v", m)
	}
	if ts := path(m, "session", "tools").([]any); len(ts) != 2 || path(ts[1].(map[string]any), "parameters", "type") != "object" {
		t.Errorf("tools %v", ts)
	}
	m = one(c.Audio(pcm(1, 2)))
	if m["type"] != "session.input_audio.append" || m["audio"] != b64(pcm(1, 2)) {
		t.Errorf("audio %v", m)
	}
	if msgs, _ := c.Audio(nil); msgs != nil {
		t.Errorf("no audio: %q", msgs)
	}
	// Muted once, and opened by the next audio.
	if m = one(c.AudioEnd()); m["type"] != "session.input_audio.mute" {
		t.Errorf("mute %v", m)
	}
	if msgs, _ := c.AudioEnd(); msgs != nil {
		t.Errorf("muted again: %q", msgs)
	}
	msgs, _ := c.Audio(pcm(1))
	if len(msgs) != 2 || decodeJSON(t, msgs[0])["type"] != "session.input_audio.unmute" || decodeJSON(t, msgs[1])["type"] != "session.input_audio.append" {
		t.Errorf("unmute %q", msgs)
	}
	one(c.Audio(pcm(1)))

	m = one(c.Text("你好", true))
	part := func() any { return path(path(m, "item", "content").([]any)[0].(map[string]any), "text") }
	if m["type"] != "session.item.create" || path(m, "item", "role") != "user" || part() != "你好" {
		t.Errorf("text %v", m)
	}
	m = one(c.Prompt("打招呼"))
	if part() != "[系统提示] 打招呼" {
		t.Errorf("prompt %v", m)
	}
	m = one(c.ToolResult(ToolCall{ID: "call_1"}, json.RawMessage(`{"ok":true}`), false))
	if path(m, "item", "type") != "function_call_output" || path(m, "item", "call_id") != "call_1" || path(m, "item", "output") != `{"ok":true}` {
		t.Errorf("result %v", m)
	}

	c, _ = QwenLive.NewCodec(Config{Model: "m", InputRate: 48000})
	m = one(c.Audio(make([]byte, 9600)))
	if raw, _ := base64.StdEncoding.DecodeString(m["audio"].(string)); len(raw) != 3200 {
		t.Errorf("%d bytes of 48 kHz", len(raw))
	}
	if _, err := QwenLive.NewCodec(Config{}); !errors.Is(err, ErrConfig) {
		t.Errorf("no model: %v", err)
	}
}

func TestQwenLiveEndpoint(t *testing.T) {
	d, ok := Lookup("qwen-live")
	if !ok || d.Name() != "qwen-live" || d.Capabilities() != (Capabilities{InputRate: 16000, OutputRate: 24000}) {
		t.Fatalf("dialect %v", d)
	}
	const base = "wss://ws-1.cn-beijing.maas.aliyuncs.com/api-ws/v1/live"
	u, h, err := d.Endpoint(Endpoint{BaseURL: base, Model: "qwen-audio-4-live", APIKey: "k"})
	if err != nil || u != base+"?model=qwen-audio-4-live" || h.Get("Authorization") != "Bearer k" {
		t.Errorf("%s %v %v", u, h, err)
	}
	for _, e := range []Endpoint{{BaseURL: base, Model: "m"}, {BaseURL: base, APIKey: "k"}, {Model: "m", APIKey: "k"}, {BaseURL: ":", Model: "m", APIKey: "k"}} {
		if _, _, err := d.Endpoint(e); !errors.Is(err, ErrConfig) {
			t.Errorf("%+v: %v", e, err)
		}
	}
}

// The recordings are of real calls on 2027-01-02, with the peaks of the
// audio for the audio itself: t is when a message came, in ms after
// session.updated.
func TestQwenLiveRecorded(t *testing.T) {
	for name, want := range map[string][]string{
		"talk": {
			"ready", "audio", "model: 主人，今天有什么可以帮你？", "turn_done",
			"audio", "user: 你好，帮我记一个待办，明天下午3点给客户回电话。", "audio", `tool_call create_task{"title": "给客户回电话", "due": "明天下午3点"}`, "audio",
			"model: 好，我来帮你记一下。", "turn_done",
			"audio", "model: 记好了，明天下午3点给客户回电话。", "turn_done",
			"audio", "user: 给我详细讲讲怎么准备一次客户拜访，多说几点。", "audio", "model: 准备客户拜访，可以从这几个方面来。先做背景调研，了解对方公司、", "audio",
			"model: 业务和近期动态。再明确这次拜访的目标，是想推进合作、解决疑问还是维护关系。", "turn_done",
			"audio", "user: 等一下，不用说了，改成后天上午10点。", "audio", `tool_call create_task{"title": "给客户回电话", "due": "后天上午10点"}`, "audio",
			"model: 好，我来帮你改成后天上午10点。", "turn_done",
			"audio", "model: 记好了，后天上午10点给客户回电话。", "turn_done", "go_away",
		},
		"bye": {
			"ready", "audio", "user: 好的，没别的事了，挂电话吧，再见。", "audio", `tool_call end_call{"reason": "用户要求挂断电话"}`, "audio",
			"model: 好，再见，拜拜。", "turn_done", "go_away",
		},
	} {
		t.Run(name, func(t *testing.T) {
			raw, err := os.ReadFile("testdata/qwenlive-" + name + ".jsonl")
			if err != nil {
				t.Fatal(err)
			}
			c, _ := QwenLive.NewCodec(Config{Model: "qwen-audio-4-live"})
			s := &liveStream{t: t, c: c}
			var usage Usage
			for sc := bufio.NewScanner(bytes.NewReader(raw)); sc.Scan(); {
				var line struct {
					T     int             `json:"t"`
					Peaks []int           `json:"peaks"`
					Msg   json.RawMessage `json:"msg"`
				}
				if err := json.Unmarshal(sc.Bytes(), &line); err != nil {
					t.Fatal(err)
				}
				m := string(line.Msg)
				if line.Peaks != nil {
					m = peaks(line.Peaks...)
				}
				for _, e := range s.msg(m) {
					usage = usage.Add(e.Usage)
					if e.Kind != KindAudio {
						t.Logf("%6d %s %s", line.T, kinds([]Event{e}), e.Text)
					}
				}
			}
			s.want(want...)
			if want := map[string]time.Duration{"talk": 46914 * time.Millisecond, "bye": 14953 * time.Millisecond}[name]; usage.Billed != want {
				t.Errorf("billed %v, want %v", usage.Billed, want)
			}
		})
	}
}
