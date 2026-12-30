package gemini

import "encoding/json/jsontext"

// Multi-word members match case-insensitively and ignore underscores, since
// Google's REST API also takes snake_case names such as system_instruction.

// Request is a generateContent or streamGenerateContent request body. The
// model and streaming are in the URL.
type Request struct {
	Contents          []Content                 `json:"contents"`
	SystemInstruction *Content                  `json:"systemInstruction,omitzero,case:ignore"`
	Tools             []Tool                    `json:"tools,omitzero"`
	ToolConfig        *ToolConfig               `json:"toolConfig,omitzero,case:ignore"`
	GenerationConfig  *GenerationConfig         `json:"generationConfig,omitzero,case:ignore"`
	SafetySettings    jsontext.Value            `json:"safetySettings,omitzero,case:ignore"`
	CachedContent     string                    `json:"cachedContent,omitzero,case:ignore"`
	Extra             map[string]jsontext.Value `json:",embed"`
}

// Content is one turn: role user or model.
type Content struct {
	Role  string `json:"role,omitzero"`
	Parts []Part `json:"parts"`
}

// Part is one part of a turn.
type Part struct {
	Text             *string           `json:"text,omitzero"`
	Thought          bool              `json:"thought,omitzero"`
	ThoughtSignature string            `json:"thoughtSignature,omitzero,case:ignore"`
	InlineData       *Blob             `json:"inlineData,omitzero,case:ignore"`
	FileData         *FileData         `json:"fileData,omitzero,case:ignore"`
	FunctionCall     *FunctionCall     `json:"functionCall,omitzero,case:ignore"`
	FunctionResponse *FunctionResponse `json:"functionResponse,omitzero,case:ignore"`
}

// Blob is inline data.
type Blob struct {
	MimeType string `json:"mimeType,case:ignore"`
	Data     string `json:"data"`
}

// FileData refers to a file by URI.
type FileData struct {
	MimeType string `json:"mimeType,omitzero,case:ignore"`
	FileURI  string `json:"fileUri,case:ignore"`
}

// FunctionCall is a call the model made.
type FunctionCall struct {
	ID   string         `json:"id,omitzero"`
	Name string         `json:"name"`
	Args jsontext.Value `json:"args,omitzero"`
}

// FunctionResponse is the result of a call.
type FunctionResponse struct {
	ID       string         `json:"id,omitzero"`
	Name     string         `json:"name"`
	Response jsontext.Value `json:"response"`
}

// Tool declares functions, or holds a built-in tool such as googleSearch in
// Extra.
type Tool struct {
	FunctionDeclarations []FunctionDeclaration     `json:"functionDeclarations,omitzero,case:ignore"`
	Extra                map[string]jsontext.Value `json:",embed"`
}

// FunctionDeclaration declares a function. Parameters is Google's Schema;
// ParametersJSONSchema is JSON Schema.
type FunctionDeclaration struct {
	Name                 string         `json:"name"`
	Description          string         `json:"description,omitzero"`
	Parameters           jsontext.Value `json:"parameters,omitzero"`
	ParametersJSONSchema jsontext.Value `json:"parametersJsonSchema,omitzero,case:ignore"`
}

// ToolConfig constrains function calling.
type ToolConfig struct {
	FunctionCallingConfig *FunctionCallingConfig `json:"functionCallingConfig,omitzero,case:ignore"`
}

// FunctionCallingConfig is the function calling mode.
type FunctionCallingConfig struct {
	Mode                 string   `json:"mode,omitzero"`
	AllowedFunctionNames []string `json:"allowedFunctionNames,omitzero,case:ignore"`
}

// GenerationConfig holds the sampling and output options.
type GenerationConfig struct {
	Temperature        *float64                  `json:"temperature,omitzero"`
	TopP               *float64                  `json:"topP,omitzero,case:ignore"`
	TopK               *int                      `json:"topK,omitzero,case:ignore"`
	MaxOutputTokens    int                       `json:"maxOutputTokens,omitzero,case:ignore"`
	StopSequences      []string                  `json:"stopSequences,omitzero,case:ignore"`
	ResponseMimeType   string                    `json:"responseMimeType,omitzero,case:ignore"`
	ResponseSchema     jsontext.Value            `json:"responseSchema,omitzero,case:ignore"`
	ResponseJSONSchema jsontext.Value            `json:"responseJsonSchema,omitzero,case:ignore"`
	ThinkingConfig     *ThinkingConfig           `json:"thinkingConfig,omitzero,case:ignore"`
	Extra              map[string]jsontext.Value `json:",embed"`
}

// ThinkingConfig configures thinking.
type ThinkingConfig struct {
	ThinkingBudget  *int   `json:"thinkingBudget,omitzero,case:ignore"`
	ThinkingLevel   string `json:"thinkingLevel,omitzero,case:ignore"`
	IncludeThoughts bool   `json:"includeThoughts,omitzero,case:ignore"`
}

// Response is a response body, and each chunk of a stream.
type Response struct {
	Candidates     []Candidate     `json:"candidates"`
	PromptFeedback *PromptFeedback `json:"promptFeedback,omitzero,case:ignore"`
	UsageMetadata  *UsageMetadata  `json:"usageMetadata,omitzero,case:ignore"`
	ModelVersion   string          `json:"modelVersion,omitzero,case:ignore"`
	ResponseID     string          `json:"responseId,omitzero,case:ignore"`
	Error          *ErrorBody      `json:"error,omitzero"`
}

// Candidate is one generated turn.
type Candidate struct {
	Content      Content `json:"content"`
	FinishReason string  `json:"finishReason,omitzero,case:ignore"`
	Index        int     `json:"index"`
	// Grounding is what the search and other grounding tools found.
	Grounding *Grounding `json:"groundingMetadata,omitzero,case:ignore"`
}

// Grounding tells the searches of a grounded turn.
type Grounding struct {
	WebSearchQueries []string         `json:"webSearchQueries,omitzero,case:ignore"`
	GroundingChunks  []GroundingChunk `json:"groundingChunks,omitzero,case:ignore"`
}

// GroundingChunk is a source: a web page or a place on Google Maps.
type GroundingChunk struct {
	Web  jsontext.Value `json:"web,omitzero"`
	Maps jsontext.Value `json:"maps,omitzero"`
}

// PromptFeedback reports a blocked prompt.
type PromptFeedback struct {
	BlockReason string `json:"blockReason,omitzero,case:ignore"`
}

// UsageMetadata counts tokens. PromptTokenCount includes cached tokens;
// CandidatesTokenCount excludes thoughts.
type UsageMetadata struct {
	PromptTokenCount        int64 `json:"promptTokenCount,case:ignore"`
	CachedContentTokenCount int64 `json:"cachedContentTokenCount,omitzero,case:ignore"`
	CandidatesTokenCount    int64 `json:"candidatesTokenCount,case:ignore"`
	ThoughtsTokenCount      int64 `json:"thoughtsTokenCount,omitzero,case:ignore"`
	ToolUsePromptTokenCount int64 `json:"toolUsePromptTokenCount,omitzero,case:ignore"`
	TotalTokenCount         int64 `json:"totalTokenCount,case:ignore"`
	// ServiceTier is the tier that served the request.
	ServiceTier string `json:"serviceTier,omitzero,case:ignore"`
}

// ErrorResponse is an error response body.
type ErrorResponse struct {
	Error ErrorBody `json:"error"`
}

// ErrorBody describes an error.
type ErrorBody struct {
	Code    int           `json:"code"`
	Message string        `json:"message"`
	Status  string        `json:"status"`
	Details []ErrorDetail `json:"details,omitzero"`
}

// errorInfo is the type of the google.rpc.ErrorInfo detail, whose reason
// carries loom.Error.Code.
const errorInfo = "type.googleapis.com/google.rpc.ErrorInfo"

// ErrorDetail is one of an error's details. Only google.rpc.ErrorInfo's
// reason is read.
type ErrorDetail struct {
	Type   string `json:"@type"`
	Reason string `json:"reason,omitzero"`
}
