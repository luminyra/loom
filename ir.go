package loom

import "encoding/json/jsontext"

// Role is the author of a [Message]. System instructions are kept apart in
// [Request.System], and tool results are parts of user messages, so a
// conversation has only these two roles.
type Role string

// The roles of a conversation.
const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

// Request is a model request in the dialect-neutral form that every dialect
// decodes into and encodes from.
type Request struct {
	// Model is the model name. Gemini carries it in the URL, so a request
	// decoded from Gemini has an empty Model.
	Model string
	// System holds the system or developer instructions, as text parts.
	System []Part
	// Messages is the conversation, oldest first.
	Messages []Message
	// Tools are the functions the model may call.
	Tools []Tool
	// ToolChoice constrains tool use. Nil leaves it to the target's default.
	ToolChoice *ToolChoice
	// ParallelToolCalls, when not nil, allows or forbids several tool calls
	// in one turn.
	ParallelToolCalls *bool
	// MaxTokens caps the generated tokens, including reasoning. Zero is unset.
	MaxTokens int
	// Temperature, TopP and TopK are the sampling parameters; nil is unset.
	Temperature *float64
	TopP        *float64
	TopK        *int
	// Stop lists stop sequences.
	Stop []string
	// Reasoning enables or tunes thinking. Nil leaves the model's default.
	Reasoning *Reasoning
	// Format asks for JSON output. Nil is plain text.
	Format *Format
	// Stream asks for a streamed response. Gemini carries it in the URL.
	Stream bool
	// User identifies the end user to the provider, for abuse detection.
	User string
	// WebSearch, when not nil, lets the model search the web with the
	// provider's built-in search tool: Responses' web_search tool, Chat
	// Completions' web_search_options, Anthropic's web_search server tool
	// or Gemini's google_search tool.
	WebSearch *WebSearch
	// Extra holds the members that the source dialect's decoder did not
	// understand. The encoder of the same dialect writes them back; other
	// dialects ignore them.
	Extra Extra
}

// Extra keeps members of a request or response that have no neutral form,
// such as provider-specific options.
type Extra struct {
	// Dialect is the name of the dialect the members came from.
	Dialect string
	// Members maps member names to their JSON values.
	Members map[string]jsontext.Value
}

// For reports the members to write back when encoding for dialect name.
func (e Extra) For(name string) map[string]jsontext.Value {
	if e.Dialect != name {
		return nil
	}
	return e.Members
}

// Message is one turn of the conversation.
type Message struct {
	Role  Role
	Parts []Part
}

// PartKind is the kind of a [Part].
type PartKind uint8

// The kinds of content a message or response holds.
const (
	// PartText is text, in Text.
	PartText PartKind = iota + 1
	// PartImage is an image, in Media.
	PartImage
	// PartFile is a document such as a PDF, in Media.
	PartFile
	// PartToolCall is a call the model made, in ToolCall.
	PartToolCall
	// PartToolResult is the result of a call, in ToolResult. It appears in
	// user messages only.
	PartToolResult
	// PartThinking is the model's reasoning, in Text, with an opaque
	// Signature that some providers require back unchanged.
	PartThinking
	// PartRedactedThinking is reasoning the provider encrypted, in Signature.
	PartRedactedThinking
	// PartWebSearch is a web search that the provider's built-in tool ran,
	// in Search. It appears in responses only.
	PartWebSearch
)

var partNames = [...]string{"", "text", "image", "file", "tool call", "tool result", "thinking", "redacted thinking", "web search"}

// String returns the name of the part kind, such as "tool call".
func (k PartKind) String() string {
	if int(k) < len(partNames) {
		return partNames[k]
	}
	return "unknown"
}

// Part is one piece of content.
type Part struct {
	Kind PartKind
	// Text is the text of a text or thinking part.
	Text string
	// Signature is the opaque token that proves a thinking part, the data of
	// a redacted thinking part, or a Gemini thought signature attached to
	// any part. See [Signature].
	Signature Signature
	// Media is the content of an image or file part.
	Media *Media
	// ToolCall is the call of a tool call part.
	ToolCall *ToolCall
	// ToolResult is the result of a tool result part.
	ToolResult *ToolResult
	// Cache marks a prompt-cache breakpoint after this part. Only Anthropic
	// has explicit breakpoints; other dialects cache automatically and
	// ignore it.
	Cache *Cache
	// Search is the search of a web search part.
	Search *Search
	// Citations bind a text part of a response to the web sources it
	// draws on.
	Citations []Citation
}

// Text returns a text part.
func Text(s string) Part { return Part{Kind: PartText, Text: s} }

// Media is an image or a document, given inline, by URL or by a provider's
// file ID.
type Media struct {
	// MIMEType is the media type, such as image/png or application/pdf.
	MIMEType string
	// Data is the content, base64 encoded, when given inline.
	Data string
	// URL locates the content when it is not inline.
	URL string
	// FileID names a file uploaded to the provider. It is meaningful only
	// to the provider that issued it.
	FileID string
	// Filename is the document's name, when known.
	Filename string
	// Detail is OpenAI's image detail level: low, high or auto.
	Detail string
}

// ToolCall is a function call made by the model.
type ToolCall struct {
	// ID identifies the call, so that its result can refer to it.
	ID string
	// Name is the function's name.
	Name string
	// Args is the JSON object of arguments. It may be empty.
	Args jsontext.Value
}

// ToolResult is the result of a [ToolCall], returned by the client.
type ToolResult struct {
	// CallID is the ID of the call this result answers.
	CallID string
	// Name is the called function's name, when known. Gemini requires it;
	// encoders look it up from the conversation when it is empty.
	Name string
	// Content is the result, as text and image parts.
	Content []Part
	// IsError reports a failed call.
	IsError bool
}

// WebSearch asks for the provider's built-in web search, with the options
// that the dialects share. A dialect without an option drops it.
type WebSearch struct {
	// Required makes the model search before it answers: a tool choice
	// that names the search tool, or Responses' "required" when it is the
	// only tool.
	Required bool
	// MaxUses caps the searches of one response: Anthropic's max_uses,
	// Responses' max_tool_calls. Zero is the provider's default.
	MaxUses int
	// AllowedDomains and BlockedDomains limit the sites searched.
	AllowedDomains []string
	BlockedDomains []string
	// Location localizes the results.
	Location *Location
	// ContextSize is OpenAI's search_context_size: low, medium or high.
	ContextSize string
}

// Location is an approximate user location for web search.
type Location struct {
	// Country is a two-letter ISO country code, such as US or CN.
	Country string
	Region  string
	City    string
	// Timezone is an IANA time zone, such as Asia/Shanghai.
	Timezone string
}

// Search is one web search a provider ran for a response.
type Search struct {
	// ID identifies the search, such as a Responses web_search_call item or
	// an Anthropic server_tool_use block.
	ID string
	// Query is what was searched, when the provider says.
	Query string
	// Sources are the results the model was given, in the provider's
	// order.
	Sources []Source
	// Error is the provider's error code when the search failed, such as
	// Anthropic's max_uses_exceeded.
	Error string
}

// Source is one web search result.
type Source struct {
	URL   string
	Title string
	// Snippet is an excerpt of the page, when the provider gives one.
	Snippet string
	// PageAge is how old the page is, as the provider writes it.
	PageAge string
}

// Citation binds a span of a text part to a web source.
type Citation struct {
	URL   string
	Title string
	// Snippet is the text cited from the source, such as Anthropic's
	// cited_text.
	Snippet string
	// Start and End delimit the cited span of the part's text, in Unicode
	// code points from the start of the part, End exclusive. A citation
	// with End zero is bound to no span.
	Start int
	End   int
}

// Cache is a prompt-cache breakpoint.
type Cache struct {
	// TTL is the cache lifetime, "5m" or "1h". Empty means the default.
	TTL string
}

// Tool is a function the model may call.
type Tool struct {
	Name        string
	Description string
	// Parameters is the JSON Schema of the arguments object.
	Parameters jsontext.Value
	// Strict asks for arguments that always match the schema.
	Strict *bool
	// Cache marks a prompt-cache breakpoint after this tool.
	Cache *Cache
}

// ToolChoiceMode says whether and which tools the model must call.
type ToolChoiceMode uint8

// The tool choice modes.
const (
	// ToolAuto lets the model decide.
	ToolAuto ToolChoiceMode = iota
	// ToolNone forbids tool calls.
	ToolNone
	// ToolRequired requires at least one tool call.
	ToolRequired
	// ToolNamed requires a call to the tool in Name.
	ToolNamed
)

// ToolChoice constrains tool use.
type ToolChoice struct {
	Mode ToolChoiceMode
	// Name is the required tool for [ToolNamed].
	Name string
}

// Reasoning tunes the model's thinking. Effort and BudgetTokens are two
// views of the same setting; encoders use the one their dialect has and
// derive it from the other when it is unset.
type Reasoning struct {
	// Effort is minimal, low, medium, high, xhigh or max. Not every model
	// takes them all.
	Effort string
	// BudgetTokens is the token budget for thinking.
	BudgetTokens int
	// Disabled turns thinking off where the dialect allows it.
	Disabled bool
}

// Effort budgets used to convert between [Reasoning.Effort] and
// [Reasoning.BudgetTokens].
var effortBudgets = []struct {
	effort string
	budget int
}{{"minimal", 1024}, {"low", 2048}, {"medium", 8192}, {"high", 24576}}

// Budget returns BudgetTokens, or a budget derived from Effort. The levels
// above high get the budget of high, which every thinking model takes.
func (r *Reasoning) Budget() int {
	if r.BudgetTokens > 0 {
		return r.BudgetTokens
	}
	for _, e := range effortBudgets {
		if e.effort == r.Effort {
			return e.budget
		}
	}
	switch r.Effort {
	case "xhigh", "max":
		return effortBudgets[len(effortBudgets)-1].budget
	}
	return 8192
}

// Level returns Effort, or an effort derived from BudgetTokens.
func (r *Reasoning) Level() string {
	if r.Effort != "" {
		return r.Effort
	}
	if r.BudgetTokens == 0 {
		return "medium"
	}
	for _, e := range effortBudgets {
		if r.BudgetTokens <= e.budget {
			return e.effort
		}
	}
	return "high"
}

// FormatKind is the kind of structured output.
type FormatKind uint8

// The output formats.
const (
	// FormatJSON asks for any JSON object.
	FormatJSON FormatKind = iota + 1
	// FormatJSONSchema asks for JSON that matches Schema.
	FormatJSONSchema
)

// Format asks for structured output.
type Format struct {
	Kind   FormatKind
	Name   string
	Schema jsontext.Value
	Strict *bool
}

// StopReason says why the model stopped.
type StopReason uint8

// The stop reasons.
const (
	// StopEnd is a natural end of the turn.
	StopEnd StopReason = iota + 1
	// StopMaxTokens is the token limit.
	StopMaxTokens
	// StopSequence is a stop sequence, in StopSequence.
	StopSequence
	// StopToolUse is a turn that ends with tool calls.
	StopToolUse
	// StopContentFilter is output withheld by a safety filter.
	StopContentFilter
	// StopRefusal is a refusal by the model.
	StopRefusal
	// StopPause is a long turn the provider paused, to be continued by
	// sending the response back.
	StopPause
)

var stopNames = [...]string{"", "end", "max tokens", "stop sequence", "tool use", "content filter", "refusal", "pause"}

// String returns the name of the stop reason, such as "max tokens".
func (s StopReason) String() string {
	if int(s) < len(stopNames) {
		return stopNames[s]
	}
	return "unknown"
}

// Response is a complete model response.
type Response struct {
	ID    string
	Model string
	// Created is the creation time in Unix seconds, or zero when unknown.
	Created int64
	// Parts is the assistant's output: text, thinking, tool calls, web
	// searches and generated images.
	Parts        []Part
	Stop         StopReason
	StopSequence string
	// RawStop is the provider's own value behind Stop, such as "length",
	// "end_turn", "MAX_TOKENS" or a Responses incomplete reason. It is
	// empty when the response named none. Encoders ignore it.
	RawStop string
	Usage   Usage
	// Unseen counts the bytes of generated output that Parts leaves out:
	// further choices, and the input of custom tools. A gateway that
	// estimates the tokens of a response without Usage counts them too.
	Unseen int
}

// Usage counts the tokens of one request in one convention for every
// dialect: the input buckets do not overlap, so the billed input is their
// sum, and Output includes Reasoning.
type Usage struct {
	// Input is the input that was neither read from nor written to a cache.
	Input int64
	// CacheRead is the input read from a prompt cache.
	CacheRead int64
	// CacheWrite5m and CacheWrite1h are the input written to a prompt cache
	// with the provider's short and long lifetime, which cost differently:
	// five minutes and one hour at Anthropic, 30 minutes and 12 hours at
	// OpenAI.
	CacheWrite5m int64
	CacheWrite1h int64
	// Output is the generated output, including reasoning.
	Output int64
	// Reasoning is the part of Output spent on reasoning.
	Reasoning int64
	// WebSearches counts the searches of the provider's built-in web search
	// tool, which providers bill per call.
	WebSearches int64
	// OtherCalls counts what providers bill apart from these tokens and
	// searches: the calls of other hosted tools, such as image generation,
	// code interpreter and file search in the Responses API, and the turns
	// of another model, such as Anthropic's advisor.
	OtherCalls int64
	// ServiceTier is the processing tier the provider says it served the
	// request at, in its own words, where the tier sets the price: OpenAI's
	// and Gemini's service tier, and "fast" for Anthropic's fast mode. It is
	// empty when the provider did not say.
	ServiceTier string
}

// TotalInput returns all input tokens, cached or not.
func (u Usage) TotalInput() int64 { return u.Input + u.CacheRead + u.CacheWrite5m + u.CacheWrite1h }

// Total returns all input and output tokens.
func (u Usage) Total() int64 { return u.TotalInput() + u.Output }

// IsZero reports whether neither tokens nor calls were counted.
func (u Usage) IsZero() bool {
	u.ServiceTier = ""
	return u == Usage{}
}
