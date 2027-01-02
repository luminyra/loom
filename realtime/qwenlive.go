package realtime

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"
)

// QwenLive is the Qwen-Audio-Live API of Alibaba Cloud Model Studio
// (Bailian), with the full-duplex model qwen-audio-4-live. It is served on
// the domain of a workspace alone, so Endpoint.BaseURL is required:
// wss://<WorkspaceId>.cn-beijing.maas.aliyuncs.com/api-ws/v1/live. It takes
// audio at 16 kHz and speaks at 24 kHz, its sessions cannot be resumed, and
// it bills the time of the session, in Usage.Billed, not tokens.
//
// The model decides by itself when to speak, and stops by itself when the
// caller speaks over it. It cannot be asked for a response: it answers what
// it hears, the first message of a session and the results of tools, but
// seldom a later text. What it sends is one stream of audio in real time, silence included,
// without a word on where a reply starts or ends. The codec finds the
// replies in it: it passes on speech alone and ends the turn once the model
// has been silent for a while. As the audio comes no faster than it is
// played, there is nothing to drop when the model stops, and the codec
// reports no KindInterrupted.
//
// A provider that ended the session may leave the connection open: the last
// event of a session is a KindGoAway without TimeLeft.
var QwenLive Dialect = qwenLive{}

type qwenLive struct{}

func (qwenLive) Name() string { return "qwen-live" }

func (qwenLive) Capabilities() Capabilities {
	return Capabilities{InputRate: DefaultInputRate, OutputRate: outputRate}
}

func (qwenLive) Endpoint(e Endpoint) (string, http.Header, error) {
	switch {
	case e.APIKey == "":
		return "", nil, fmt.Errorf("%w: no API key", ErrConfig)
	case e.Model == "":
		return "", nil, fmt.Errorf("%w: no model", ErrConfig)
	case e.BaseURL == "":
		return "", nil, fmt.Errorf("%w: no base URL, which is of the workspace", ErrConfig)
	}
	u, err := url.Parse(e.BaseURL)
	if err != nil {
		return "", nil, fmt.Errorf("%w: base URL: %w", ErrConfig, err)
	}
	q := u.Query()
	q.Set("model", e.Model)
	u.RawQuery = q.Encode()
	h := http.Header{}
	h.Set("Authorization", "Bearer "+e.APIKey)
	return u.String(), h, nil
}

func (d qwenLive) NewCodec(cfg Config) (Codec, error) {
	cfg, err := check(cfg)
	if err != nil {
		return nil, err
	}
	c := &qwenLiveCodec{cfg: cfg}
	if cfg.InputRate != DefaultInputRate {
		c.resample = NewResampler(cfg.InputRate, DefaultInputRate)
	}
	return c, nil
}

// How the codec reads the stream, in samples of it: the stream itself is the
// clock, so a stalled connection ends no turn.
const (
	// liveSpeech is the level above which a sample is speech. The silence
	// between replies stays below 20.
	liveSpeech = 64
	// liveHangover is how long a silence ends the turn.
	liveHangover = 600 * outputRate / 1000
	// liveWordless is how long a turn without a sound yet, such as a tool
	// call, waits for one.
	liveWordless = 1000 * outputRate / 1000
	// liveHold is how long the words of a reply are held back. They come
	// about 400 ms before their sound, and the transcript of what the caller
	// said up to 500 ms after the first of them.
	liveHold = 500 * outputRate / 1000
	// liveInputWait closes an utterance of the caller that nothing was added
	// to for so long.
	liveInputWait = 800 * outputRate / 1000
	// liveMaxHeld bounds the words held back while the stream stands still.
	liveMaxHeld = 256
	// liveCalls is how many calls are remembered, to run each once.
	liveCalls = 64
)

type qwenLiveCodec struct {
	cfg      Config
	resample *Resampler
	muted    bool

	// The decoder's state.
	ready  bool
	clock  int64  // the samples received
	before []byte // the last frame of silence, which may hold an onset
	// active is whether a turn is open and speaking whether the model was
	// heard in it; quiet counts the samples since the last sign of it.
	active, speaking bool
	quiet            int64
	held             []liveWords
	in, out          liveUtterance
	calls            []string
	billed           time.Duration
}

// liveWords are words of the model held back since at.
type liveWords struct {
	text  string
	start float64
	at    int64
}

// liveUtterance is an utterance so far. All of its deltas carry its start.
type liveUtterance struct {
	text  strings.Builder
	start float64
	at    int64 // when the last of it came
}

func (c *qwenLiveCodec) Setup() ([][]byte, error) {
	session := map[string]any{
		"modalities": []string{"text", "audio"},
		"delegation": map[string]string{"type": "none"},
	}
	if c.cfg.Voice != "" {
		session["voice"] = c.cfg.Voice
	}
	if c.cfg.Instructions != "" {
		session["instructions"] = c.cfg.Instructions
	}
	if len(c.cfg.Tools) > 0 {
		session["tools"] = (&openAICodec{cfg: c.cfg}).tools()
	}
	return marshal(map[string]any{"type": "session.update", "event_id": "setup", "session": session})
}

// Audio appends to the input, which it opens again after AudioEnd.
func (c *qwenLiveCodec) Audio(pcm []byte) ([][]byte, error) {
	if c.resample != nil {
		pcm = c.resample.Process(pcm)
	}
	if len(pcm) == 0 {
		return nil, nil
	}
	frame := map[string]string{"type": "session.input_audio.append", "audio": base64.StdEncoding.EncodeToString(pcm)}
	if c.muted {
		c.muted = false
		return marshal(map[string]string{"type": "session.input_audio.unmute"}, frame)
	}
	return marshal(frame)
}

func (c *qwenLiveCodec) AudioEnd() ([][]byte, error) {
	if c.muted {
		return nil, nil
	}
	c.muted = true
	return marshal(map[string]string{"type": "session.input_audio.mute"})
}

// Text adds a user message, which the model may leave without an answer.
func (c *qwenLiveCodec) Text(text string, _ bool) ([][]byte, error) {
	return marshal(map[string]any{"type": "session.item.create", "item": map[string]any{
		"type": "message", "role": "user", "content": []map[string]string{{"type": "input_text", "text": text}},
	}})
}

// Prompt sends the instructions as a message, marked as not the caller's. The
// model follows one at the start of a session, such as a greeting to say.
func (c *qwenLiveCodec) Prompt(instructions string) ([][]byte, error) {
	return c.Text("[系统提示] "+instructions, true)
}

func (c *qwenLiveCodec) ToolResult(call ToolCall, output json.RawMessage, _ bool) ([][]byte, error) {
	return marshal(map[string]any{"type": "session.item.create", "item": map[string]string{
		"type": "function_call_output", "call_id": call.ID, "output": string(output),
	}})
}

type qwenLiveServer struct {
	Type  string  `json:"type"`
	Delta string  `json:"delta"`
	Start float64 `json:"start_ms"`
	Event *struct {
		Type string `json:"type"`
		Item struct {
			Type      string `json:"type"`
			Name      string `json:"name"`
			CallID    string `json:"call_id"`
			Arguments string `json:"arguments"`
		} `json:"item"`
	} `json:"event"`
	Usage *struct {
		Seconds float64  `json:"seconds"`
		Active  *float64 `json:"active_seconds"`
	} `json:"usage"`
	Error *struct {
		Type    string `json:"type"`
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func (c *qwenLiveCodec) Decode(msg []byte) ([]Event, error) {
	var m qwenLiveServer
	if err := json.Unmarshal(msg, &m); err != nil {
		return nil, fmt.Errorf("realtime: qwen-live message: %w", err)
	}
	var evs []Event
	switch m.Type {
	case "session.updated":
		if !c.ready {
			c.ready = true
			evs = append(evs, Event{Kind: KindReady})
		}
	case "session.output_audio.delta":
		pcm, err := base64.StdEncoding.DecodeString(m.Delta)
		if err != nil {
			return nil, fmt.Errorf("realtime: qwen-live audio: %w", err)
		}
		evs = c.audio(pcm)
	case "session.output_transcript.delta":
		if m.Delta == "" {
			break
		}
		c.held = append(c.held, liveWords{text: m.Delta, start: m.Start, at: c.clock})
		if len(c.held) > liveMaxHeld {
			evs = c.release(evs, 1)
		}
	case "session.input_transcript.delta":
		if m.Delta == "" {
			break
		}
		if c.in.start != m.Start {
			evs = c.closeInput(evs)
		}
		c.in.start, c.in.at = m.Start, c.clock
		c.in.text.WriteString(m.Delta)
		evs = append(evs, Event{Kind: KindInputTranscript, Text: m.Delta})
		if c.out.start > c.in.start {
			// The answer is being given: this was all.
			evs = c.closeInput(evs)
		}
	case "session.event":
		e := m.Event
		if e == nil || e.Type != "response.output_item.done" || e.Item.Type != "function_call" || slices.Contains(c.calls, e.Item.CallID) {
			break
		}
		c.calls = append(c.calls, e.Item.CallID)
		c.calls = slices.Delete(c.calls, 0, max(len(c.calls)-liveCalls, 0))
		// The call is a turn of the model, also without a word.
		c.active, c.quiet = true, 0
		evs = append(c.closeInput(evs), Event{Kind: KindToolCall,
			Call: &ToolCall{ID: e.Item.CallID, Name: e.Item.Name, Arguments: arguments([]byte(e.Item.Arguments))}})
	case "session.usage.updated":
		evs = c.usage(evs, &m)
	case "session.closed":
		evs = c.closeInput(c.release(evs, len(c.held)))
		evs = c.usage(evs, &m)
		if c.active {
			evs = c.endTurn(evs)
		}
		evs = append(evs, Event{Kind: KindGoAway})
	case "error":
		e := &Error{Message: "unknown error"}
		if m.Error != nil {
			e.Code, e.Message = m.Error.Code, m.Error.Message
			if e.Code == "" {
				e.Code = m.Error.Type
			}
		}
		evs = append(evs, Event{Kind: KindError, Err: e})
	}
	return evs, nil
}

// audio takes the next frame of the stream, and with it the time passes.
func (c *qwenLiveCodec) audio(pcm []byte) []Event {
	n := int64(len(pcm) / 2)
	if n == 0 {
		return nil
	}
	c.clock += n
	due := 0
	for due < len(c.held) && c.clock-c.held[due].at >= liveHold {
		due++
	}
	evs := c.release(nil, due)

	if tail, heard := silentTail(pcm); heard {
		if !c.speaking && len(c.before) > 0 {
			evs = append(evs, Event{Kind: KindAudio, Audio: c.before, Rate: outputRate})
		}
		c.active, c.speaking, c.quiet = true, true, tail
	} else {
		c.quiet += n
	}
	if c.speaking {
		c.before = nil
		evs = append(evs, Event{Kind: KindAudio, Audio: pcm, Rate: outputRate})
	} else {
		c.before = pcm
	}

	wait := int64(liveHangover)
	if !c.speaking {
		wait = liveWordless
	}
	// Words held back are still to be heard.
	if c.active && c.quiet >= wait && len(c.held) == 0 {
		evs = c.endTurn(evs)
	}
	if c.clock-c.in.at >= liveInputWait {
		evs = c.closeInput(evs)
	}
	return evs
}

// silentTail returns how many samples of silence pcm ends in, and whether
// there is speech before them.
func silentTail(pcm []byte) (samples int64, heard bool) {
	for i := len(pcm)/2 - 1; i >= 0; i-- {
		if s := int16(binary.LittleEndian.Uint16(pcm[2*i:])); s > liveSpeech || s < -liveSpeech { //nolint:gosec // a sample
			return samples, true
		}
		samples++
	}
	return samples, false
}

// release reports the first n of the words held back.
func (c *qwenLiveCodec) release(evs []Event, n int) []Event {
	for _, w := range c.held[:n] {
		if c.out.start != w.start {
			evs = c.closeOutput(evs)
		}
		if c.in.start < w.start {
			// What the caller said goes before the answer.
			evs = c.closeInput(evs)
		}
		c.out.start = w.start
		c.out.text.WriteString(w.text)
		c.active, c.quiet = true, 0
		evs = append(evs, Event{Kind: KindOutputTranscript, Text: w.text})
	}
	c.held = slices.Delete(c.held, 0, n)
	return evs
}

func (c *qwenLiveCodec) closeInput(evs []Event) []Event {
	return c.in.close(evs, KindInputTranscript)
}

func (c *qwenLiveCodec) closeOutput(evs []Event) []Event {
	return c.out.close(evs, KindOutputTranscript)
}

// close reports the whole utterance, if there is one.
func (u *liveUtterance) close(evs []Event, kind EventKind) []Event {
	if u.text.Len() == 0 {
		return evs
	}
	evs = append(evs, Event{Kind: kind, Text: u.text.String(), Final: true})
	u.text.Reset()
	return evs
}

func (c *qwenLiveCodec) endTurn(evs []Event) []Event {
	if c.in.start < c.out.start {
		evs = c.closeInput(evs)
	}
	evs = c.closeOutput(evs)
	c.active, c.speaking, c.quiet = false, false, 0
	return append(evs, Event{Kind: KindTurnDone})
}

// usage reports what the session's count, which is of the whole session,
// gained.
func (c *qwenLiveCodec) usage(evs []Event, m *qwenLiveServer) []Event {
	if m.Usage == nil {
		return evs
	}
	s := m.Usage.Seconds
	if m.Usage.Active != nil {
		s = *m.Usage.Active
	}
	total := time.Duration(math.Round(s*1000)) * time.Millisecond
	if total <= c.billed {
		return evs
	}
	evs = append(evs, Event{Kind: KindUsage, Usage: Usage{Billed: total - c.billed}})
	c.billed = total
	return evs
}
