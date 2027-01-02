// Package realtime translates the realtime voice APIs of LLM providers to
// one provider-neutral model: the Gemini Live API, the OpenAI Realtime API,
// and two of Alibaba Cloud Model Studio (Bailian, DashScope): the Qwen-Omni
// realtime API, which speaks the OpenAI beta shape, and the full-duplex
// Qwen-Audio-Live API.
//
// A realtime session is one WebSocket on which the caller streams
// microphone audio up and receives the model's speech, transcripts and tool
// calls down. Each provider frames that differently. A [Dialect] names a
// provider's endpoint and makes a [Codec] for one session: the codec turns
// the caller's intents (set up the session, append audio, say something,
// answer a tool call) into the provider's messages, and the provider's
// messages into [Event] values of one vocabulary, with normalized [Usage]
// to bill and the provider's resumption handle where it has one.
//
// Like the rest of loom, the package does no networking: the caller dials
// the URL and headers that [Dialect.Endpoint] returns, writes every
// message a codec returns as one text frame, and passes every frame it
// receives, text or binary, to [Codec.Decode]. Routing, keys, retries,
// reconnection and billing stay with the caller.
//
// Audio is 16-bit little-endian mono PCM throughout. The caller appends it
// at [Config.InputRate] and the codec converts it to the rate the provider
// takes with a [Resampler]; the model's speech comes back at
// [Capabilities.OutputRate], 24 kHz for every dialect here.
package realtime

import (
	"encoding/json"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"
)

// Dialect is one provider's realtime API.
type Dialect interface {
	// Name is the dialect's name: gemini, openai, qwen or qwen-live.
	Name() string
	// Capabilities says what the provider supports.
	Capabilities() Capabilities
	// Endpoint returns the WebSocket URL to dial for e and the headers to
	// send with the opening handshake, which carry the key.
	Endpoint(e Endpoint) (url string, header http.Header, err error)
	// NewCodec returns the codec of one session configured as cfg.
	NewCodec(cfg Config) (Codec, error)
}

// Capabilities are what a provider's realtime API supports.
type Capabilities struct {
	// Resume reports whether a dropped session can continue where it was,
	// with the handle of a [KindResumption] event passed as Config.Resume.
	Resume bool
	// InputRate is the sample rate the provider takes audio at; a codec
	// resamples other rates to it.
	InputRate int
	// OutputRate is the sample rate of the model's speech.
	OutputRate int
}

// Endpoint is what a dialect builds the URL of a session from.
type Endpoint struct {
	// BaseURL replaces the provider's realtime URL, such as the Beijing
	// region of DashScope or a test server; empty uses the default, which
	// QwenLive does not have.
	BaseURL string
	// Model is the provider's model name.
	Model string
	// APIKey is the provider's key.
	APIKey string
}

// Config is the session the caller asks for.
type Config struct {
	// Model is the provider's model name. Required.
	Model string
	// Voice is the provider's voice name; empty leaves the provider's
	// default.
	Voice string
	// Instructions are the system instructions.
	Instructions string
	// Tools are the functions the model may call.
	Tools []Tool
	// Language is the BCP 47 tag of the conversation, such as zh-CN, when
	// known: it guides speech and transcription where the provider takes
	// it.
	Language string
	// InputRate is the sample rate of the audio the caller appends. Zero
	// means 16000.
	InputRate int
	// TranscriptionModel is the model that transcribes the caller's speech
	// for providers that take one (OpenAI); empty uses the dialect's
	// default.
	TranscriptionModel string
	// Resume is the handle of a [KindResumption] event of an earlier
	// session, for a provider whose Capabilities.Resume is true: the new
	// session continues that one. Other providers ignore it.
	Resume string
	// CompressionTrigger, when positive, asks a provider that supports it
	// (Gemini) to shrink the context to CompressionTarget tokens once it
	// passes this many, so that a long call does not cost more each turn.
	CompressionTrigger, CompressionTarget int
}

// Tool is a function the model may call.
type Tool struct {
	Name        string
	Description string
	// Parameters is the JSON Schema of the arguments, an object; nil takes
	// none. Keep to the subset every provider accepts: type, description,
	// enum, properties, required, items, nullable.
	Parameters json.RawMessage
}

// ToolCall is a call of a tool by the model.
type ToolCall struct {
	// ID identifies the call; the answer names it.
	ID   string
	Name string
	// Arguments are a JSON object.
	Arguments json.RawMessage
}

// Usage counts the tokens of a session's turns, or the time that a provider
// bills instead. Input counts exclude cached tokens, which InputCached
// counts.
type Usage struct {
	InputText   int64
	InputAudio  int64
	InputCached int64
	OutputText  int64
	OutputAudio int64
	// Billed is the time of the session, for a provider that bills it
	// (QwenLive).
	Billed time.Duration
}

// Add returns the sum of u and o.
func (u Usage) Add(o Usage) Usage {
	return Usage{
		InputText: u.InputText + o.InputText, InputAudio: u.InputAudio + o.InputAudio,
		InputCached: u.InputCached + o.InputCached,
		OutputText:  u.OutputText + o.OutputText, OutputAudio: u.OutputAudio + o.OutputAudio,
		Billed: u.Billed + o.Billed,
	}
}

// IsZero reports whether nothing was counted.
func (u Usage) IsZero() bool { return u == Usage{} }

// Total returns every token counted, without Billed.
func (u Usage) Total() int64 {
	return u.InputText + u.InputAudio + u.InputCached + u.OutputText + u.OutputAudio
}

// EventKind says what an Event reports.
type EventKind int

// The kinds of events.
const (
	// KindReady: the provider accepted the session's configuration; audio
	// may flow.
	KindReady EventKind = iota + 1
	// KindAudio: a chunk of the model's speech, in Event.Audio at
	// Event.Rate.
	KindAudio
	// KindInputTranscript: the transcript of the caller's speech. Deltas
	// come with Final false; Final true closes the utterance with its
	// whole text.
	KindInputTranscript
	// KindOutputTranscript: the transcript of the model's speech, as
	// KindInputTranscript.
	KindOutputTranscript
	// KindInterrupted: the caller spoke over the model, or started
	// speaking: drop the speech not yet played.
	KindInterrupted
	// KindTurnDone: the model finished its response.
	KindTurnDone
	// KindToolCall: the model calls a tool, in Event.Call. Answer it with
	// Codec.ToolResult.
	KindToolCall
	// KindToolCancel: the model withdrew the calls of Event.CallIDs.
	KindToolCancel
	// KindUsage: the tokens of a response, in Event.Usage, to add up. It
	// comes before KindTurnDone, or before KindInterrupted for a response
	// cut short. Time billed comes every few seconds instead.
	KindUsage
	// KindResumption: a handle to resume the session with, in
	// Event.Handle, when Event.Resumable.
	KindResumption
	// KindGoAway: the provider will close the connection in
	// Event.TimeLeft; reconnect, with the last resumption handle. Without
	// TimeLeft the session may be over already and the connection left open:
	// close it.
	KindGoAway
	// KindError: the provider reported an error, in Event.Err.
	KindError
)

var kindNames = map[EventKind]string{
	KindReady: "ready", KindAudio: "audio", KindInputTranscript: "input_transcript",
	KindOutputTranscript: "output_transcript", KindInterrupted: "interrupted", KindTurnDone: "turn_done",
	KindToolCall: "tool_call", KindToolCancel: "tool_cancel", KindUsage: "usage", KindResumption: "resumption",
	KindGoAway: "go_away", KindError: "error",
}

func (k EventKind) String() string {
	if s, ok := kindNames[k]; ok {
		return s
	}
	return fmt.Sprintf("EventKind(%d)", int(k))
}

// Event is something the provider reported.
type Event struct {
	Kind EventKind
	// Audio is PCM16 at Rate, for KindAudio.
	Audio []byte
	Rate  int
	// Text and Final, for the transcripts.
	Text  string
	Final bool
	// Call, for KindToolCall.
	Call *ToolCall
	// CallIDs, for KindToolCancel.
	CallIDs []string
	// Usage, for KindUsage.
	Usage Usage
	// Handle and Resumable, for KindResumption.
	Handle    string
	Resumable bool
	// TimeLeft, for KindGoAway.
	TimeLeft time.Duration
	// Err, for KindError.
	Err *Error
}

// Error is an error the provider reported in the session.
type Error struct {
	// Code is the provider's code or type, such as invalid_request_error.
	Code    string
	Message string
}

func (e *Error) Error() string {
	if e.Code == "" {
		return "realtime: " + e.Message
	}
	return "realtime: " + e.Code + ": " + e.Message
}

// Codec encodes the caller's intents into one session's messages and
// decodes the provider's. Every message it returns is a JSON document to
// send as one text frame. The encoding methods keep the state of the
// input audio and Decode that of the transcripts: the two may run on
// different goroutines, but each on one at a time.
type Codec interface {
	// Setup returns the messages to send right after the connection opens.
	Setup() ([][]byte, error)
	// Audio appends PCM16 at Config.InputRate to the input.
	Audio(pcm []byte) ([][]byte, error)
	// AudioEnd tells the provider that the input paused, as when the
	// caller mutes, where the provider wants to know.
	AudioEnd() ([][]byte, error)
	// Text adds a user message to the conversation, and asks for a
	// response when respond is true.
	Text(text string, respond bool) ([][]byte, error)
	// Prompt asks for a response now that follows instructions, such as a
	// greeting to say.
	Prompt(instructions string) ([][]byte, error)
	// ToolResult answers call with output, a JSON value, and asks the model
	// to go on when respond is true; providers that always go on ignore
	// respond.
	ToolResult(call ToolCall, output json.RawMessage, respond bool) ([][]byte, error)
	// Decode returns the events of one message from the provider.
	Decode(msg []byte) ([]Event, error)
}

// ErrConfig reports a configuration a dialect cannot use.
var ErrConfig = errors.New("realtime: invalid configuration")

// DefaultInputRate is the rate of Config.InputRate zero.
const DefaultInputRate = 16000

// outputRate is the rate of the speech of every dialect here.
const outputRate = 24000

// Dialects returns the dialects of the package.
func Dialects() []Dialect { return []Dialect{Gemini, OpenAI, Qwen, QwenLive} }

// Lookup returns the dialect named name, ignoring case.
func Lookup(name string) (Dialect, bool) {
	for _, d := range Dialects() {
		if strings.EqualFold(d.Name(), name) {
			return d, true
		}
	}
	return nil, false
}

// check validates cfg and fills its defaults.
func check(cfg Config) (Config, error) {
	if strings.TrimSpace(cfg.Model) == "" {
		return cfg, fmt.Errorf("%w: no model", ErrConfig)
	}
	if cfg.InputRate == 0 {
		cfg.InputRate = DefaultInputRate
	}
	if cfg.InputRate < 8000 || cfg.InputRate > 48000 {
		return cfg, fmt.Errorf("%w: input rate %d Hz", ErrConfig, cfg.InputRate)
	}
	for _, t := range cfg.Tools {
		if t.Name == "" {
			return cfg, fmt.Errorf("%w: a tool without a name", ErrConfig)
		}
		if len(t.Parameters) > 0 && !isObject(t.Parameters) {
			return cfg, fmt.Errorf("%w: the parameters of %s are not a JSON object", ErrConfig, t.Name)
		}
	}
	return cfg, nil
}

// isObject reports whether raw is a JSON object.
func isObject(raw json.RawMessage) bool {
	v := jsontext.Value(raw)
	return v.IsValid(jsontext.AllowDuplicateNames(true), jsontext.AllowInvalidUTF8(true)) && v.Kind() == '{'
}

// arguments returns raw as a JSON object for a tool call: itself when it is
// one, {} when empty, and else {"_raw": raw as a string}, so that a tool
// rejects malformed arguments instead of the codec.
func arguments(raw []byte) json.RawMessage {
	s := strings.TrimSpace(string(raw))
	switch {
	case s == "" || s == "null":
		return json.RawMessage("{}")
	case isObject(json.RawMessage(s)):
		return json.RawMessage(s)
	}
	b, _ := json.Marshal(map[string]string{"_raw": s}) //nolint:errchkjson // a map of strings
	return b
}

// language returns the ISO 639-1 code of a BCP 47 tag, such as zh for
// zh-CN.
func language(tag string) string {
	base, _, _ := strings.Cut(strings.ReplaceAll(tag, "_", "-"), "-")
	return strings.ToLower(base)
}

// marshal encodes each of vs.
func marshal(vs ...any) ([][]byte, error) {
	out := make([][]byte, 0, len(vs))
	for _, v := range vs {
		b, err := json.Marshal(v)
		if err != nil {
			return nil, err
		}
		out = append(out, b)
	}
	return out, nil
}
