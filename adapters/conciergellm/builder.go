package conciergellm

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
)

// OpenAIChatRequest wraps the payload and HTTP headers for the builder.
type OpenAIChatRequest struct {
	Payload OpenAIRequestPayload
	Headers http.Header
}

// OpenAIRequestPayload is the JSON payload for OpenAI-compatible chat endpoints.
type OpenAIRequestPayload struct {
	Model           string          `json:"model"`
	Messages        []Message       `json:"messages"`
	Temperature     *float64        `json:"temperature,omitempty"`
	MaxTokens       *int            `json:"max_tokens,omitempty"`
	ReasoningEffort string          `json:"reasoning_effort,omitempty"`
	ResponseFormat  *ResponseFormat `json:"response_format,omitempty"`
	PromptCacheKey  string          `json:"prompt_cache_key,omitempty"`
}

// Message is a chat message.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ResponseFormat specifies the response format.
type ResponseFormat struct {
	Type string `json:"type"`
}

// Capability modifies a request.
type Capability[Req any] interface {
	Name() string
	OwnedFields() []string
	Apply(req *Req)
	Check(req Req, model string) error
}

// RequestBuilder builds a request by combining capabilities.
type RequestBuilder[Req any] struct {
	caps []Capability[Req]
}

// NewRequestBuilder creates a new RequestBuilder.
func NewRequestBuilder[Req any](caps ...Capability[Req]) *RequestBuilder[Req] {
	return &RequestBuilder[Req]{caps: caps}
}

// Build validates and applies all capabilities to the request.
func (b *RequestBuilder[Req]) Build(req *Req, model string) error {
	owners := make(map[string]string)
	for _, c := range b.caps {
		for _, field := range c.OwnedFields() {
			if owner, exists := owners[field]; exists {
				return fmt.Errorf("overlapping capability: field %q claimed by %q and %q", field, owner, c.Name())
			}
			owners[field] = c.Name()
		}
	}

	for _, c := range b.caps {
		c.Apply(req)
	}

	for _, c := range b.caps {
		if err := c.Check(*req, model); err != nil {
			return fmt.Errorf("capability %q check failed: %w", c.Name(), err)
		}
	}

	return nil
}

type withModel struct{ model string }

func WithModel(model string) Capability[OpenAIChatRequest]           { return &withModel{model: model} }
func (c *withModel) Name() string                                    { return "WithModel" }
func (c *withModel) OwnedFields() []string                           { return []string{"model"} }
func (c *withModel) Apply(req *OpenAIChatRequest)                    { req.Payload.Model = c.model }
func (c *withModel) Check(req OpenAIChatRequest, model string) error { return nil }

type withMaxTokens struct{ n int }

func WithMaxTokens(n int) Capability[OpenAIChatRequest] { return &withMaxTokens{n: n} }
func (c *withMaxTokens) Name() string                   { return "WithMaxTokens" }
func (c *withMaxTokens) OwnedFields() []string          { return []string{"max_tokens"} }
func (c *withMaxTokens) Apply(req *OpenAIChatRequest) {
	n := c.n
	req.Payload.MaxTokens = &n
}
func (c *withMaxTokens) Check(req OpenAIChatRequest, model string) error { return nil }

type withTemperature struct{ t float64 }

func WithTemperature(t float64) Capability[OpenAIChatRequest] { return &withTemperature{t: t} }
func (c *withTemperature) Name() string                       { return "WithTemperature" }
func (c *withTemperature) OwnedFields() []string              { return []string{"temperature"} }
func (c *withTemperature) Apply(req *OpenAIChatRequest) {
	t := c.t
	req.Payload.Temperature = &t
}
func (c *withTemperature) Check(req OpenAIChatRequest, model string) error { return nil }

type withReasoningEffort struct{ effort string }

func WithReasoningEffort(effort string) Capability[OpenAIChatRequest] {
	return &withReasoningEffort{effort: effort}
}
func (c *withReasoningEffort) Name() string          { return "WithReasoningEffort" }
func (c *withReasoningEffort) OwnedFields() []string { return []string{"reasoning_effort"} }
func (c *withReasoningEffort) Apply(req *OpenAIChatRequest) {
	req.Payload.ReasoningEffort = c.effort
}
func (c *withReasoningEffort) Check(req OpenAIChatRequest, model string) error {
	if c.effort != "low" && c.effort != "medium" && c.effort != "high" {
		return fmt.Errorf("invalid reasoning effort: %q", c.effort)
	}
	if req.Payload.Temperature != nil && *req.Payload.Temperature != 0 {
		return errors.New("temperature must be 0 when reasoning effort is set")
	}
	return nil
}

type withJSONObjectMode struct{}

func WithJSONObjectMode() Capability[OpenAIChatRequest] { return &withJSONObjectMode{} }
func (c *withJSONObjectMode) Name() string              { return "WithJSONObjectMode" }
func (c *withJSONObjectMode) OwnedFields() []string     { return []string{"response_format"} }
func (c *withJSONObjectMode) Apply(req *OpenAIChatRequest) {
	req.Payload.ResponseFormat = &ResponseFormat{Type: "json_object"}
}
func (c *withJSONObjectMode) Check(req OpenAIChatRequest, model string) error { return nil }

type withTenantLocalityKey struct {
	secret       []byte
	tenant       string
	workflowID   string
	agentRole    string
	frozenPrefix string
}

func WithTenantLocalityKey(secret []byte, tenant, workflowID, agentRole, frozenPrefix string) Capability[OpenAIChatRequest] {
	return &withTenantLocalityKey{
		secret:       secret,
		tenant:       tenant,
		workflowID:   workflowID,
		agentRole:    agentRole,
		frozenPrefix: frozenPrefix,
	}
}

func (c *withTenantLocalityKey) Name() string { return "WithTenantLocalityKey" }
func (c *withTenantLocalityKey) OwnedFields() []string {
	return []string{"prompt_cache_key", "x-mtc-locality-key", "x-mtc-agent-role", "x-mtc-workflow-id"}
}
func (c *withTenantLocalityKey) Apply(req *OpenAIChatRequest) {
	hFrozen := sha256.Sum256([]byte(c.frozenPrefix))
	mac := hmac.New(sha256.New, c.secret)

	writeString := func(s string) {
		_ = binary.Write(mac, binary.BigEndian, int64(len(s)))
		_, _ = mac.Write([]byte(s))
	}

	writeBytes := func(b []byte) {
		_ = binary.Write(mac, binary.BigEndian, int64(len(b)))
		_, _ = mac.Write(b)
	}

	writeString(c.tenant)
	writeString(c.agentRole)
	writeBytes(hFrozen[:])

	keyHash := hex.EncodeToString(mac.Sum(nil))

	req.Payload.PromptCacheKey = keyHash

	if req.Headers == nil {
		req.Headers = make(http.Header)
	}
	req.Headers.Set("X-Mtc-Locality-Key", keyHash)
	req.Headers.Set("X-Mtc-Agent-Role", c.agentRole)
	req.Headers.Set("X-Mtc-Workflow-Id", c.workflowID)
}

func (c *withTenantLocalityKey) Check(req OpenAIChatRequest, model string) error { return nil }
