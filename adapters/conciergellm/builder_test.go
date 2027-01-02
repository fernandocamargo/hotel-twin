package conciergellm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	conciergellm "example.com/hotel-twin/services/concierge-llm"
	"github.com/everything-dies/mechanization-takes-command/platform"
)

func TestRequestBuilder_Conflict(t *testing.T) {
	b := NewRequestBuilder(WithModel("gpt-4"), WithModel("gpt-3.5-turbo"))
	var req OpenAIChatRequest
	err := b.Build(&req, "gpt-4")
	if err == nil {
		t.Fatal("expected conflict error, got nil")
	}
	if !strings.Contains(err.Error(), "overlapping capability") || !strings.Contains(err.Error(), "model") {
		t.Fatalf("unexpected error message: %v", err)
	}
}

func TestRequestBuilder_CheckFailure(t *testing.T) {
	b := NewRequestBuilder(WithReasoningEffort("invalid"))
	var req OpenAIChatRequest
	err := b.Build(&req, "o1")
	if err == nil {
		t.Fatal("expected validation error, got nil")
	}

	b2 := NewRequestBuilder(WithReasoningEffort("high"), WithTemperature(0.5))
	var req2 OpenAIChatRequest
	err = b2.Build(&req2, "o1")
	if err == nil {
		t.Fatal("expected validation error for temperature != 0 with reasoning effort, got nil")
	}
}

func TestRequestBuilder_LocalityKey(t *testing.T) {
	secret := []byte("secret")
	c1 := WithTenantLocalityKey(secret, "tenant-alpha-99", "wf1", "roleA", "prefix")
	c2 := WithTenantLocalityKey(secret, "tenant-alpha-99", "wf1", "roleA", "prefix")
	c3 := WithTenantLocalityKey(secret, "tenant-beta-01", "wf1", "roleA", "prefix")

	var req1, req2, req3 OpenAIChatRequest
	c1.Apply(&req1)
	c2.Apply(&req2)
	c3.Apply(&req3)

	if req1.Payload.PromptCacheKey == "" {
		t.Fatal("expected prompt_cache_key to be set")
	}
	if req1.Payload.PromptCacheKey != req2.Payload.PromptCacheKey {
		t.Fatal("expected identical keys for same inputs")
	}
	if req1.Payload.PromptCacheKey == req3.Payload.PromptCacheKey {
		t.Fatal("expected distinct keys for different tenants")
	}

	if req1.Headers.Get("X-Mtc-Locality-Key") != req1.Payload.PromptCacheKey {
		t.Fatal("header mismatch")
	}
	if req1.Headers.Get("X-Mtc-Agent-Role") != "roleA" {
		t.Fatal("role mismatch")
	}
	if req1.Headers.Get("X-Mtc-Workflow-Id") != "wf1" {
		t.Fatal("workflow id mismatch")
	}

	rawPayload, err := json.Marshal(req1.Payload)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(rawPayload), "tenant-alpha-99") {
		t.Fatal("raw tenant leaked in payload")
	}
	for k, vals := range req1.Headers {
		for _, v := range vals {
			if strings.Contains(k, "tenant-alpha-99") || strings.Contains(v, "tenant-alpha-99") {
				t.Fatalf("raw tenant leaked in header %s=%s", k, v)
			}
		}
	}
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestOpenAICompatClient_TriageReview_WithBuilderAndLocalityOnWire(t *testing.T) {
	var capturedHeader http.Header
	var capturedBody []byte

	client := &OpenAICompatClient{
		BaseURL:        "http://test",
		Model:          "gpt-4",
		APIKey:         "test",
		LocalitySecret: []byte("cluster-hmac-secret"),
		HTTPClient: &http.Client{
			Transport: roundTripperFunc(func(req *http.Request) (*http.Response, error) {
				var err error
				capturedBody, err = io.ReadAll(req.Body)
				if err != nil {
					return nil, err
				}
				capturedHeader = req.Header.Clone()

				resp := `{"choices": [{"message": {"content": "{\"sentiment\": \"positive\", \"category\": \"general\", \"priority\": \"normal\", \"summary\": \"great\"}"}}]}`
				return &http.Response{
					StatusCode: http.StatusOK,
					Body:       io.NopCloser(strings.NewReader(resp)),
				}, nil
			}),
		},
	}

	ctx := platform.WithFileTenant(context.Background(), "grand-palace-secret-tenant")
	res, err := client.TriageReview(ctx, conciergellm.TriageRequest{
		ReviewID: "rev-42",
		Text:     "great stay",
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Sentiment != "positive" {
		t.Fatalf("expected positive, got %s", res.Sentiment)
	}

	var payload map[string]any
	if err := json.Unmarshal(capturedBody, &payload); err != nil {
		t.Fatalf("invalid wire JSON: %v", err)
	}
	if payload["model"] != "gpt-4" {
		t.Fatalf("unexpected model: %v", payload["model"])
	}
	if temp, ok := payload["temperature"].(float64); !ok || temp != 0 {
		t.Fatalf("unexpected temperature: %v", payload["temperature"])
	}

	localityKey := capturedHeader.Get("X-Mtc-Locality-Key")
	if localityKey == "" {
		t.Fatal("missing X-Mtc-Locality-Key header on wire")
	}
	if payload["prompt_cache_key"] != localityKey {
		t.Fatalf("prompt_cache_key %v != X-Mtc-Locality-Key %q", payload["prompt_cache_key"], localityKey)
	}
	if capturedHeader.Get("X-Mtc-Agent-Role") != "concierge-triage" {
		t.Fatalf("unexpected X-Mtc-Agent-Role: %q", capturedHeader.Get("X-Mtc-Agent-Role"))
	}
	if capturedHeader.Get("X-Mtc-Workflow-Id") != "rev-42" {
		t.Fatalf("unexpected X-Mtc-Workflow-Id: %q", capturedHeader.Get("X-Mtc-Workflow-Id"))
	}
	if strings.Contains(string(capturedBody), "grand-palace-secret-tenant") {
		t.Fatal("raw tenant leaked into wire payload")
	}
	if strings.Contains(localityKey, "grand-palace-secret-tenant") {
		t.Fatal("raw tenant leaked into locality header")
	}
}
