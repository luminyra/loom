package anthropic

import (
	"strconv"
	"strings"
)

// modelRules says how a model takes its thinking and sampling settings and a
// forced tool, after
// https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
// and https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools.
type modelRules struct {
	// adaptive models take thinking {"type":"adaptive"} with
	// output_config.effort; the others a token budget.
	adaptive bool
	// disable: the model accepts thinking {"type":"disabled"}. The others
	// always think.
	disable bool
	// effort: the model accepts output_config.effort, and xhigh its level
	// xhigh.
	effort, xhigh bool
	// fixedSampling: the model refuses temperature, top_p and top_k.
	fixedSampling bool
	// oneSampling: the model refuses temperature and top_p together.
	oneSampling bool
	// noForce: the model refuses a tool_choice that forces a call, and
	// noForceBudget: it does while it thinks by a token budget.
	noForce, noForceBudget bool
}

// AcceptsForcedTool reports whether model takes a tool_choice of type "any"
// or "tool". The newest Claude models answer one with status 400, and a
// Claude model with an unknown name counts as one of them. Those that take it
// still refuse it with thinking {"type":"enabled"}.
func AcceptsForcedTool(model string) bool { return !rulesOf(model).noForce }

// rulesOf reads the rules from a model name, also one with a cloud
// platform's prefix and suffix, such as
// "us.anthropic.claude-opus-4-5-20251101-v1:0". Claude 4.5 and earlier need
// the budget form, and so do other vendors' models behind an
// Anthropic-compatible API. Claude 4.6 and later are adaptive, and so is a
// Claude model with an unknown name, as every new one is.
func rulesOf(model string) modelRules {
	_, name, ok := strings.Cut(strings.ToLower(model), "claude-")
	if !ok {
		return modelRules{disable: true}
	}
	major, minor := claudeVersion(name)
	version := major*100 + minor
	switch {
	case version == 0:
		preview := strings.HasPrefix(name, "mythos-preview")
		return modelRules{adaptive: true, effort: true, xhigh: !preview, fixedSampling: true, noForce: !preview}
	case version < 406:
		return modelRules{disable: true, effort: version == 405 && strings.Contains(name, "opus"), oneSampling: version >= 400, noForceBudget: true}
	}
	r := modelRules{adaptive: true, effort: true, xhigh: version > 406, fixedSampling: version > 406, oneSampling: true}
	switch {
	case strings.Contains(name, "fable"), strings.Contains(name, "mythos"):
		r.noForce = version > 500
	case strings.Contains(name, "haiku"):
		r.disable = version == 505
		r.noForce = version > 505
	default:
		r.disable = version <= 500
		r.noForce = version > 500
	}
	return r
}

// claudeVersion reads the version of a model name after "claude-", such as
// opus-4-5-20251101 or 3-7-sonnet, or 0 when it has none.
func claudeVersion(name string) (major, minor int) {
	tokens := strings.FieldsFunc(name, func(r rune) bool { return strings.ContainsRune("-._@:/", r) })
	for i, t := range tokens {
		if major = versionPart(strings.TrimPrefix(t, "v")); major == 0 {
			continue
		}
		if i+1 < len(tokens) {
			minor = versionPart(tokens[i+1])
		}
		return major, minor
	}
	return 0, 0
}

// versionPart reads a number of one or two digits; a longer one is a date.
func versionPart(s string) int {
	n, err := strconv.ParseUint(s, 10, 8)
	if err != nil || len(s) > 2 {
		return 0
	}
	return int(n)
}

// level returns the level to send for effort, or "" for the model's
// default.
func (r modelRules) level(effort string) string {
	switch effort {
	case "minimal":
		return "low"
	case "low", "medium", "high":
		return effort
	case "xhigh", "max":
		if !r.adaptive || (effort == "xhigh" && !r.xhigh) {
			return "high"
		}
		return effort
	}
	return ""
}
