package realtime

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
)

// OpenAI is the OpenAI Realtime API (GA), on its WebSocket transport, keyed
// with an API key. Its sessions cannot be resumed; it takes and speaks
// audio at 24 kHz, so a codec resamples the caller's input.
var OpenAI Dialect = openAI{}

// Qwen is the Qwen-Omni realtime API of Alibaba Cloud Model Studio
// (Bailian, DashScope), which speaks the OpenAI Realtime beta shape. Its
// sessions cannot be resumed; it takes audio at 16 kHz and speaks at
// 24 kHz.
var Qwen Dialect = openAI{qwen: true}

// The default URLs of the two APIs. QwenURL is DashScope's international
// (Singapore) region; the Beijing region is
// wss://dashscope.aliyuncs.com/api-ws/v1/realtime.
const (
	OpenAIURL = "wss://api.openai.com/v1/realtime"
	QwenURL   = "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime"
)

// DefaultTranscriptionModel transcribes the caller's speech on OpenAI.
const DefaultTranscriptionModel = "gpt-4o-mini-transcribe"

// qwenTranscriptionModel transcribes the caller's speech on Qwen.
const qwenTranscriptionModel = "gummy-realtime-v1"

type openAI struct{ qwen bool }

func (d openAI) Name() string {
	if d.qwen {
		return "qwen"
	}
	return "openai"
}

func (d openAI) Capabilities() Capabilities {
	in := outputRate
	if d.qwen {
		in = DefaultInputRate
	}
	return Capabilities{InputRate: in, OutputRate: outputRate}
}

func (d openAI) Endpoint(e Endpoint) (string, http.Header, error) {
	if e.APIKey == "" {
		return "", nil, fmt.Errorf("%w: no API key", ErrConfig)
	}
	if e.Model == "" {
		return "", nil, fmt.Errorf("%w: no model", ErrConfig)
	}
	base := e.BaseURL
	if base == "" {
		base = OpenAIURL
		if d.qwen {
			base = QwenURL
		}
	}
	u, err := url.Parse(base)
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

func (d openAI) NewCodec(cfg Config) (Codec, error) {
	cfg, err := check(cfg)
	if err != nil {
		return nil, err
	}
	c := &openAICodec{cfg: cfg, qwen: d.qwen}
	if rate := d.Capabilities().InputRate; rate != cfg.InputRate {
		c.resample = NewResampler(cfg.InputRate, rate)
	}
	return c, nil
}

type openAICodec struct {
	cfg      Config
	qwen     bool
	resample *Resampler

	// The decoder's state.
	in, out strings.Builder
	ready   bool
}

type openAITool struct {
	Type        string          `json:"type"`
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

func (c *openAICodec) tools() []openAITool {
	out := make([]openAITool, len(c.cfg.Tools))
	for i, t := range c.cfg.Tools {
		params := t.Parameters
		if len(params) == 0 {
			params = json.RawMessage(`{"type":"object","properties":{}}`)
		}
		out[i] = openAITool{Type: "function", Name: t.Name, Description: t.Description, Parameters: params}
	}
	return out
}

func (c *openAICodec) Setup() ([][]byte, error) {
	turn := map[string]string{"type": "semantic_vad"}
	var session map[string]any
	if c.qwen {
		// The beta shape: flat formats and voice.
		transcription := map[string]string{"model": qwenTranscriptionModel}
		session = map[string]any{
			"modalities":                []string{"text", "audio"},
			"input_audio_format":        "pcm16",
			"output_audio_format":       "pcm16",
			"turn_detection":            turn,
			"input_audio_transcription": transcription,
		}
		if c.cfg.Voice != "" {
			session["voice"] = c.cfg.Voice
		}
	} else {
		transcription := map[string]string{"model": c.cfg.TranscriptionModel}
		if transcription["model"] == "" {
			transcription["model"] = DefaultTranscriptionModel
		}
		if c.cfg.Language != "" {
			transcription["language"] = language(c.cfg.Language)
		}
		output := map[string]any{"format": map[string]any{"type": "audio/pcm", "rate": outputRate}}
		if c.cfg.Voice != "" {
			output["voice"] = c.cfg.Voice
		}
		session = map[string]any{
			"type":              "realtime",
			"model":             c.cfg.Model,
			"output_modalities": []string{"audio"},
			"audio": map[string]any{
				"input": map[string]any{
					"format":         map[string]any{"type": "audio/pcm", "rate": outputRate},
					"turn_detection": turn,
					"transcription":  transcription,
				},
				"output": output,
			},
		}
	}
	if c.cfg.Instructions != "" {
		session["instructions"] = c.cfg.Instructions
	}
	if len(c.cfg.Tools) > 0 {
		session["tools"] = c.tools()
		session["tool_choice"] = "auto"
	}
	return marshal(map[string]any{"type": "session.update", "session": session})
}

func (c *openAICodec) Audio(pcm []byte) ([][]byte, error) {
	if c.resample != nil {
		pcm = c.resample.Process(pcm)
	}
	if len(pcm) == 0 {
		return nil, nil
	}
	return marshal(map[string]string{"type": "input_audio_buffer.append", "audio": base64.StdEncoding.EncodeToString(pcm)})
}

// AudioEnd sends nothing: the server's voice activity detection ends the
// caller's turns.
func (c *openAICodec) AudioEnd() ([][]byte, error) { return nil, nil }

func (c *openAICodec) Text(text string, respond bool) ([][]byte, error) {
	item := map[string]any{"type": "conversation.item.create", "item": map[string]any{
		"type": "message", "role": "user", "content": []map[string]string{{"type": "input_text", "text": text}},
	}}
	if !respond {
		return marshal(item)
	}
	return marshal(item, map[string]string{"type": "response.create"})
}

func (c *openAICodec) Prompt(instructions string) ([][]byte, error) {
	return marshal(map[string]any{"type": "response.create", "response": map[string]string{"instructions": instructions}})
}

func (c *openAICodec) ToolResult(call ToolCall, output json.RawMessage, respond bool) ([][]byte, error) {
	out := string(output)
	if !json.Valid(output) {
		b, _ := json.Marshal(out) //nolint:errchkjson // a string
		out = string(b)
	}
	item := map[string]any{"type": "conversation.item.create", "item": map[string]string{
		"type": "function_call_output", "call_id": call.ID, "output": out,
	}}
	if !respond {
		return marshal(item)
	}
	return marshal(item, map[string]string{"type": "response.create"})
}

type openAIServer struct {
	Type       string          `json:"type"`
	Delta      string          `json:"delta"`
	Transcript string          `json:"transcript"`
	CallID     string          `json:"call_id"`
	Name       string          `json:"name"`
	Arguments  string          `json:"arguments"`
	Response   *openAIResponse `json:"response"`
	Error      *struct {
		Type    string `json:"type"`
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

type openAIResponse struct {
	Status string `json:"status"`
	Usage  *struct {
		InputTokens        int64         `json:"input_tokens"`
		OutputTokens       int64         `json:"output_tokens"`
		InputTokenDetails  openAIDetails `json:"input_token_details"`
		OutputTokenDetails openAIDetails `json:"output_token_details"`
	} `json:"usage"`
}

type openAIDetails struct {
	TextTokens   int64 `json:"text_tokens"`
	AudioTokens  int64 `json:"audio_tokens"`
	CachedTokens int64 `json:"cached_tokens"`
}

func (c *openAICodec) Decode(msg []byte) ([]Event, error) {
	var m openAIServer
	if err := json.Unmarshal(msg, &m); err != nil {
		return nil, fmt.Errorf("realtime: %s message: %w", c.name(), err)
	}
	var evs []Event
	switch m.Type {
	case "session.updated":
		if !c.ready {
			c.ready = true
			evs = append(evs, Event{Kind: KindReady})
		}
	case "response.output_audio.delta", "response.audio.delta":
		pcm, err := base64.StdEncoding.DecodeString(m.Delta)
		if err != nil {
			return nil, fmt.Errorf("realtime: %s audio: %w", c.name(), err)
		}
		if len(pcm) > 0 {
			evs = append(evs, Event{Kind: KindAudio, Audio: pcm, Rate: outputRate})
		}
	case "response.output_audio_transcript.delta", "response.audio_transcript.delta":
		if m.Delta != "" {
			c.out.WriteString(m.Delta)
			evs = append(evs, Event{Kind: KindOutputTranscript, Text: m.Delta})
		}
	case "response.output_audio_transcript.done", "response.audio_transcript.done":
		text := m.Transcript
		if text == "" {
			text = c.out.String()
		}
		c.out.Reset()
		if text != "" {
			evs = append(evs, Event{Kind: KindOutputTranscript, Text: text, Final: true})
		}
	case "conversation.item.input_audio_transcription.delta":
		if m.Delta != "" {
			c.in.WriteString(m.Delta)
			evs = append(evs, Event{Kind: KindInputTranscript, Text: m.Delta})
		}
	case "conversation.item.input_audio_transcription.completed":
		text := m.Transcript
		if text == "" {
			text = c.in.String()
		}
		c.in.Reset()
		if text != "" {
			evs = append(evs, Event{Kind: KindInputTranscript, Text: text, Final: true})
		}
	case "input_audio_buffer.speech_started":
		evs = append(evs, Event{Kind: KindInterrupted})
	case "response.function_call_arguments.done":
		evs = append(evs, Event{Kind: KindToolCall, Call: &ToolCall{ID: m.CallID, Name: m.Name, Arguments: arguments([]byte(m.Arguments))}})
	case "response.done":
		if r := m.Response; r != nil && r.Usage != nil {
			u := r.Usage
			in, out := u.InputTokenDetails, u.OutputTokenDetails
			usage := Usage{OutputText: out.TextTokens, OutputAudio: out.AudioTokens, InputCached: in.CachedTokens}
			if in.TextTokens+in.AudioTokens > 0 {
				// The cached tokens are part of the text and audio counts;
				// take them from text first.
				usage.InputText = max(in.TextTokens-in.CachedTokens, 0)
				usage.InputAudio = max(in.AudioTokens-max(in.CachedTokens-in.TextTokens, 0), 0)
			} else {
				usage.InputText = max(u.InputTokens-in.CachedTokens, 0)
			}
			if out.TextTokens+out.AudioTokens == 0 {
				usage.OutputText = u.OutputTokens
			}
			if !usage.IsZero() {
				evs = append(evs, Event{Kind: KindUsage, Usage: usage})
			}
		}
		evs = append(evs, Event{Kind: KindTurnDone})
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

func (c *openAICodec) name() string {
	if c.qwen {
		return "qwen"
	}
	return "openai"
}
