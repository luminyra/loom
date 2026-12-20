package realtime

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"time"
)

// Gemini is the Gemini Live API (BidiGenerateContent) of the Gemini
// Developer API, keyed with an API key. It resumes sessions, takes audio
// at 16 kHz (other rates are declared in the MIME type) and speaks at
// 24 kHz.
var Gemini Dialect = gemini{}

// GeminiURL is the default URL of the Gemini Live API.
const GeminiURL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"

type gemini struct{}

func (gemini) Name() string { return "gemini" }

func (gemini) Capabilities() Capabilities {
	return Capabilities{Resume: true, InputRate: DefaultInputRate, OutputRate: outputRate}
}

func (gemini) Endpoint(e Endpoint) (string, http.Header, error) {
	if e.APIKey == "" {
		return "", nil, fmt.Errorf("%w: no API key", ErrConfig)
	}
	u := e.BaseURL
	if u == "" {
		u = GeminiURL
	}
	h := http.Header{}
	h.Set("X-Goog-Api-Key", e.APIKey)
	return u, h, nil
}

func (gemini) NewCodec(cfg Config) (Codec, error) {
	cfg, err := check(cfg)
	if err != nil {
		return nil, err
	}
	return &geminiCodec{cfg: cfg, mime: "audio/pcm;rate=" + strconv.Itoa(cfg.InputRate)}, nil
}

type geminiCodec struct {
	cfg  Config
	mime string

	// The decoder's state: the transcripts of the turn so far, the usage
	// last reported in it, and whether the model began to answer.
	in, out   strings.Builder
	usage     Usage
	answering bool
	ready     bool
}

type geminiPart struct {
	Text       string      `json:"text,omitempty"`
	InlineData *geminiBlob `json:"inlineData,omitempty"`
}

type geminiBlob struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

type geminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []geminiPart `json:"parts"`
}

type geminiFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

func (c *geminiCodec) Setup() ([][]byte, error) {
	model := c.cfg.Model
	if !strings.HasPrefix(model, "models/") {
		model = "models/" + model
	}
	gen := map[string]any{"responseModalities": []string{"AUDIO"}}
	speech := map[string]any{}
	if c.cfg.Voice != "" {
		speech["voiceConfig"] = map[string]any{"prebuiltVoiceConfig": map[string]string{"voiceName": c.cfg.Voice}}
	}
	if c.cfg.Language != "" {
		speech["languageCode"] = c.cfg.Language
	}
	if len(speech) > 0 {
		gen["speechConfig"] = speech
	}
	setup := map[string]any{
		"model":                    model,
		"generationConfig":         gen,
		"inputAudioTranscription":  struct{}{},
		"outputAudioTranscription": struct{}{},
		// Echo from a speaker must not read as the caller speaking.
		"realtimeInputConfig": map[string]any{"automaticActivityDetection": map[string]any{
			"startOfSpeechSensitivity": "START_SENSITIVITY_LOW", "prefixPaddingMs": 300,
		}},
	}
	resumption := map[string]string{}
	if c.cfg.Resume != "" {
		resumption["handle"] = c.cfg.Resume
	}
	setup["sessionResumption"] = resumption
	if c.cfg.Instructions != "" {
		setup["systemInstruction"] = geminiContent{Parts: []geminiPart{{Text: c.cfg.Instructions}}}
	}
	if c.cfg.CompressionTrigger > 0 {
		comp := map[string]any{"triggerTokens": c.cfg.CompressionTrigger}
		if c.cfg.CompressionTarget > 0 {
			comp["slidingWindow"] = map[string]int{"targetTokens": c.cfg.CompressionTarget}
		} else {
			comp["slidingWindow"] = struct{}{}
		}
		setup["contextWindowCompression"] = comp
	}
	if len(c.cfg.Tools) > 0 {
		fns := make([]geminiFunction, len(c.cfg.Tools))
		for i, t := range c.cfg.Tools {
			fns[i] = geminiFunction(t)
		}
		setup["tools"] = []map[string]any{{"functionDeclarations": fns}}
	}
	return marshal(map[string]any{"setup": setup})
}

func (c *geminiCodec) Audio(pcm []byte) ([][]byte, error) {
	if len(pcm) == 0 {
		return nil, nil
	}
	return marshal(map[string]any{"realtimeInput": map[string]any{
		"audio": geminiBlob{MimeType: c.mime, Data: base64.StdEncoding.EncodeToString(pcm)},
	}})
}

func (c *geminiCodec) AudioEnd() ([][]byte, error) {
	return marshal(map[string]any{"realtimeInput": map[string]bool{"audioStreamEnd": true}})
}

func (c *geminiCodec) Text(text string, respond bool) ([][]byte, error) {
	return marshal(map[string]any{"clientContent": map[string]any{
		"turns":        []geminiContent{{Role: "user", Parts: []geminiPart{{Text: text}}}},
		"turnComplete": respond,
	}})
}

// Prompt sends the instructions as a user turn: the Live API has no
// response-scoped instructions.
func (c *geminiCodec) Prompt(instructions string) ([][]byte, error) {
	return c.Text(instructions, true)
}

// ToolResult answers the call; the model goes on by itself.
func (c *geminiCodec) ToolResult(call ToolCall, output json.RawMessage, _ bool) ([][]byte, error) {
	response := output
	if !isObject(output) {
		if len(output) == 0 || !json.Valid(output) {
			b, _ := json.Marshal(string(output)) //nolint:errchkjson // a string
			output = b
		}
		response = json.RawMessage(`{"output":` + string(output) + `}`)
	}
	return marshal(map[string]any{"toolResponse": map[string]any{
		"functionResponses": []map[string]any{{"id": call.ID, "name": call.Name, "response": response}},
	}})
}

type geminiServer struct {
	SetupComplete *struct{} `json:"setupComplete"`
	ServerContent *struct {
		ModelTurn *struct {
			Parts []geminiPart `json:"parts"`
		} `json:"modelTurn"`
		InputTranscription  *struct{ Text string } `json:"inputTranscription"`
		OutputTranscription *struct{ Text string } `json:"outputTranscription"`
		Interrupted         bool                   `json:"interrupted"`
		TurnComplete        bool                   `json:"turnComplete"`
	} `json:"serverContent"`
	ToolCall *struct {
		FunctionCalls []struct {
			ID   string          `json:"id"`
			Name string          `json:"name"`
			Args json.RawMessage `json:"args"`
		} `json:"functionCalls"`
	} `json:"toolCall"`
	ToolCallCancellation *struct {
		IDs []string `json:"ids"`
	} `json:"toolCallCancellation"`
	UsageMetadata *struct {
		PromptTokenCount        int64            `json:"promptTokenCount"`
		CachedContentTokenCount int64            `json:"cachedContentTokenCount"`
		ResponseTokenCount      int64            `json:"responseTokenCount"`
		PromptTokensDetails     []geminiModality `json:"promptTokensDetails"`
		CacheTokensDetails      []geminiModality `json:"cacheTokensDetails"`
		ResponseTokensDetails   []geminiModality `json:"responseTokensDetails"`
	} `json:"usageMetadata"`
	SessionResumptionUpdate *struct {
		NewHandle string `json:"newHandle"`
		Resumable bool   `json:"resumable"`
	} `json:"sessionResumptionUpdate"`
	GoAway *struct {
		TimeLeft string `json:"timeLeft"`
	} `json:"goAway"`
	Error *struct {
		Code    any    `json:"code"`
		Status  string `json:"status"`
		Message string `json:"message"`
	} `json:"error"`
}

type geminiModality struct {
	Modality   string `json:"modality"`
	TokenCount int64  `json:"tokenCount"`
}

// split returns the text and the audio tokens of details, the rest counted
// as text, out of total.
func split(total int64, details []geminiModality) (text, audio int64) {
	for _, d := range details {
		if strings.EqualFold(d.Modality, "AUDIO") {
			audio += d.TokenCount
		}
	}
	return max(total-audio, 0), audio
}

func (c *geminiCodec) Decode(msg []byte) ([]Event, error) {
	var m geminiServer
	if err := json.Unmarshal(msg, &m); err != nil {
		return nil, fmt.Errorf("realtime: gemini message: %w", err)
	}
	var evs []Event
	if m.SetupComplete != nil && !c.ready {
		c.ready = true
		evs = append(evs, Event{Kind: KindReady})
	}
	if u := m.UsageMetadata; u != nil {
		// The Live API reports the usage of the turn so far: the last report
		// of a turn is its usage.
		inText, inAudio := split(u.PromptTokenCount, u.PromptTokensDetails)
		cacheText, cacheAudio := split(u.CachedContentTokenCount, u.CacheTokensDetails)
		outText, outAudio := split(u.ResponseTokenCount, u.ResponseTokensDetails)
		c.usage = Usage{
			InputText: max(inText-cacheText, 0), InputAudio: max(inAudio-cacheAudio, 0), InputCached: u.CachedContentTokenCount,
			OutputText: outText, OutputAudio: outAudio,
		}
	}
	if tc := m.ToolCall; tc != nil {
		evs = c.answer(evs)
		for _, f := range tc.FunctionCalls {
			evs = append(evs, Event{Kind: KindToolCall, Call: &ToolCall{ID: f.ID, Name: f.Name, Arguments: arguments(f.Args)}})
		}
	}
	if cc := m.ToolCallCancellation; cc != nil && len(cc.IDs) > 0 {
		evs = append(evs, Event{Kind: KindToolCancel, CallIDs: cc.IDs})
	}
	if sc := m.ServerContent; sc != nil {
		if t := sc.InputTranscription; t != nil && t.Text != "" {
			c.in.WriteString(t.Text)
			evs = append(evs, Event{Kind: KindInputTranscript, Text: t.Text})
		}
		if sc.ModelTurn != nil {
			evs = c.answer(evs)
			for _, p := range sc.ModelTurn.Parts {
				if p.InlineData == nil || !strings.HasPrefix(p.InlineData.MimeType, "audio/") {
					continue
				}
				pcm, err := base64.StdEncoding.DecodeString(p.InlineData.Data)
				if err != nil {
					return evs, fmt.Errorf("realtime: gemini audio: %w", err)
				}
				evs = append(evs, Event{Kind: KindAudio, Audio: pcm, Rate: rateOf(p.InlineData.MimeType)})
			}
		}
		if t := sc.OutputTranscription; t != nil && t.Text != "" {
			evs = c.answer(evs)
			c.out.WriteString(t.Text)
			evs = append(evs, Event{Kind: KindOutputTranscript, Text: t.Text})
		}
		if sc.Interrupted {
			// An interrupted turn may never complete: its usage so far is
			// reported now, before the next turn's reports replace it.
			evs = c.flushUsage(c.closeTurn(evs))
			evs = append(evs, Event{Kind: KindInterrupted})
		}
		if sc.TurnComplete {
			evs = c.flushUsage(c.closeTurn(evs))
			evs = append(evs, Event{Kind: KindTurnDone})
		}
	}
	if r := m.SessionResumptionUpdate; r != nil {
		evs = append(evs, Event{Kind: KindResumption, Handle: r.NewHandle, Resumable: r.Resumable && r.NewHandle != ""})
	}
	if g := m.GoAway; g != nil {
		evs = append(evs, Event{Kind: KindGoAway, TimeLeft: parseDuration(g.TimeLeft)})
	}
	if e := m.Error; e != nil {
		code := e.Status
		if code == "" && e.Code != nil {
			code = fmt.Sprint(e.Code)
		}
		evs = append(evs, Event{Kind: KindError, Err: &Error{Code: code, Message: e.Message}})
	}
	return evs, nil
}

// answer closes the caller's utterance when the model begins to answer.
func (c *geminiCodec) answer(evs []Event) []Event {
	if c.answering {
		return evs
	}
	c.answering = true
	return c.closeInput(evs)
}

func (c *geminiCodec) closeInput(evs []Event) []Event {
	if c.in.Len() > 0 {
		evs = append(evs, Event{Kind: KindInputTranscript, Text: c.in.String(), Final: true})
		c.in.Reset()
	}
	return evs
}

// closeTurn closes both transcripts of the turn.
// flushUsage reports the usage of the turn so far, if any, and resets it.
func (c *geminiCodec) flushUsage(evs []Event) []Event {
	if !c.usage.IsZero() {
		evs = append(evs, Event{Kind: KindUsage, Usage: c.usage})
		c.usage = Usage{}
	}
	return evs
}

func (c *geminiCodec) closeTurn(evs []Event) []Event {
	evs = c.closeInput(evs)
	if c.out.Len() > 0 {
		evs = append(evs, Event{Kind: KindOutputTranscript, Text: c.out.String(), Final: true})
		c.out.Reset()
	}
	c.answering = false
	return evs
}

// rateOf reads the rate of an audio MIME type such as
// audio/pcm;rate=24000, or the default output rate.
func rateOf(mime string) int {
	for param := range strings.SplitSeq(mime, ";") {
		if v, ok := strings.CutPrefix(strings.TrimSpace(param), "rate="); ok {
			if n, err := strconv.Atoi(v); err == nil && n > 0 {
				return n
			}
		}
	}
	return outputRate
}

// parseDuration reads a protobuf JSON duration such as "9.5s".
func parseDuration(s string) time.Duration {
	d, err := time.ParseDuration(s)
	if err != nil {
		return 0
	}
	return d
}
