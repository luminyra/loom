package loom

import (
	"errors"
	"net/http"
)

// Errors returned by this package. Compare them with [errors.Is].
var (
	// ErrTruncated reports EOF before the upstream dialect’s terminal event.
	ErrTruncated = errors.New("loom: truncated stream")
	// ErrMalformed reports a body that is not valid JSON of the expected
	// shape.
	ErrMalformed = errors.New("loom: malformed body")
	// ErrStateful reports a request that refers to state kept by its
	// provider, such as an OpenAI Responses previous_response_id, and so
	// cannot be translated for another provider.
	ErrStateful = errors.New("loom: request depends on provider-side state")
	// ErrLossy reports a feature the target dialect cannot express, when
	// [Options.Loss] refuses losses.
	ErrLossy = errors.New("loom: lossy conversion")
)

// LossError reports a dropped feature. It matches [ErrLossy].
type LossError struct{ Feature string }

// Error describes the feature that the conversion dropped.
func (e *LossError) Error() string { return "loom: lossy conversion: " + e.Feature }

// Is reports whether target is [ErrLossy].
func (e *LossError) Is(target error) bool { return target == ErrLossy }

// Malformed wraps err so that it matches [ErrMalformed]. It is for dialect
// implementations.
func Malformed(err error) error {
	if err == nil {
		return nil
	}
	return &malformedError{err}
}

type malformedError struct{ err error }

func (e *malformedError) Error() string        { return "loom: malformed body: " + e.err.Error() }
func (e *malformedError) Unwrap() error        { return e.err }
func (e *malformedError) Is(target error) bool { return target == ErrMalformed }

// ErrorKind classifies a provider error the same way for every dialect.
type ErrorKind uint8

// The error kinds.
const (
	// ErrorServer is an internal error of the provider, or one that fits no
	// other kind.
	ErrorServer ErrorKind = iota
	// ErrorInvalidRequest is a request the provider rejected as invalid.
	ErrorInvalidRequest
	// ErrorAuthentication is a missing or invalid credential.
	ErrorAuthentication
	// ErrorPermission is a credential without access to the resource.
	ErrorPermission
	// ErrorNotFound is an unknown model or resource.
	ErrorNotFound
	// ErrorTooLarge is a request over the provider's size limit.
	ErrorTooLarge
	// ErrorRateLimit is a rate limit or an exhausted quota.
	ErrorRateLimit
	// ErrorOverloaded is a provider that is temporarily over capacity.
	ErrorOverloaded
	// ErrorTimeout is a request that took too long.
	ErrorTimeout
)

var kindNames = [...]string{"server", "invalid request", "authentication", "permission", "not found", "too large", "rate limit", "overloaded", "timeout"}

// String returns the name of the kind, such as "rate limit".
func (k ErrorKind) String() string {
	if int(k) < len(kindNames) {
		return kindNames[k]
	}
	return "unknown"
}

// Error is a provider error in neutral form.
type Error struct {
	Kind ErrorKind
	// Status is the HTTP status the provider returned, or zero.
	Status int
	// Message is the provider's message.
	Message string
	// Type is the provider's own error type or code, such as
	// "overloaded_error".
	Type string
	// Code is a stable, machine-readable reason for a client to act on,
	// such as a gateway's own "web_search_unsupported", beside the kind.
	// Encoders write it where the dialect has a place for it: OpenAI's
	// error.code, a code member next to Anthropic's error.type, and the
	// reason of a google.rpc.ErrorInfo detail in Gemini. Decoders read
	// it back from those places, and OpenAI's error.code, from any
	// provider, also fills Type.
	Code string
}

// Error describes the provider's error response: its kind and message.
func (e *Error) Error() string {
	if e.Message == "" {
		return "loom: provider error: " + e.Kind.String()
	}
	return "loom: provider error: " + e.Message
}

// KindOf classifies an HTTP status.
func KindOf(status int) ErrorKind {
	switch {
	case status == http.StatusBadRequest, status == http.StatusUnprocessableEntity, status == http.StatusMethodNotAllowed:
		return ErrorInvalidRequest
	case status == http.StatusUnauthorized:
		return ErrorAuthentication
	case status == http.StatusForbidden, status == http.StatusPaymentRequired:
		return ErrorPermission
	case status == http.StatusNotFound:
		return ErrorNotFound
	case status == http.StatusRequestEntityTooLarge:
		return ErrorTooLarge
	case status == http.StatusTooManyRequests:
		return ErrorRateLimit
	case status == 529, status == http.StatusServiceUnavailable:
		return ErrorOverloaded
	case status == http.StatusGatewayTimeout, status == http.StatusRequestTimeout:
		return ErrorTimeout
	}
	if status >= 400 && status < 500 {
		return ErrorInvalidRequest
	}
	return ErrorServer
}

// StatusOf returns the usual HTTP status of an error kind.
func StatusOf(kind ErrorKind) int {
	switch kind {
	case ErrorInvalidRequest:
		return http.StatusBadRequest
	case ErrorAuthentication:
		return http.StatusUnauthorized
	case ErrorPermission:
		return http.StatusForbidden
	case ErrorNotFound:
		return http.StatusNotFound
	case ErrorTooLarge:
		return http.StatusRequestEntityTooLarge
	case ErrorRateLimit:
		return http.StatusTooManyRequests
	case ErrorOverloaded:
		return http.StatusServiceUnavailable
	case ErrorTimeout:
		return http.StatusGatewayTimeout
	}
	return http.StatusInternalServerError
}
