package conciergellm

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	conciergellm "example.com/hotel-twin/services/concierge-llm"
)

func TestSyntheticClient(t *testing.T) {
	c := &SyntheticClient{}

	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := c.TriageReview(ctx, conciergellm.TriageRequest{Text: "billing"})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}

	tests := []struct {
		text      string
		sentiment string
		category  string
		priority  string
	}{
		{"I want a refund for the charge", "negative", "billing", "high"},
		{"Need a clean towel", "neutral", "housekeeping", "normal"},
		{"Rude staff and slow wait", "negative", "service", "high"},
		{"Amazing and great helpful stay", "positive", "general", "normal"},
		{"Just a normal stay", "neutral", "general", "normal"},
	}

	for _, tt := range tests {
		res, err := c.TriageReview(context.Background(), conciergellm.TriageRequest{Text: tt.text})
		if err != nil {
			t.Fatal(err)
		}
		if res.Sentiment != tt.sentiment || res.Category != tt.category || res.Priority != tt.priority {
			t.Errorf("for %q, got %+v", tt.text, res)
		}
	}
}

func TestOpenAICompatClient(t *testing.T) {
	rt := roundTripperFunc(func(r *http.Request) (*http.Response, error) {
		if r.Header.Get("Authorization") != "Bearer test-key" {
			return &http.Response{StatusCode: http.StatusUnauthorized, Body: io.NopCloser(strings.NewReader(""))}, nil
		}

		type Request struct {
			Model string `json:"model"`
		}
		var req Request
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Model != "test-model" {
			return &http.Response{StatusCode: http.StatusBadRequest, Body: io.NopCloser(strings.NewReader(""))}, nil
		}

		respJSON := `{"choices": [{"message": {"content": "{\"sentiment\": \"positive\", \"category\": \"general\", \"priority\": \"normal\", \"summary\": \"Good stay\"}"}}]}`

		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": []string{"application/json"}},
			Body:       io.NopCloser(strings.NewReader(respJSON)),
		}, nil
	})

	c := &OpenAICompatClient{
		BaseURL:    "http://test",
		Model:      "test-model",
		APIKey:     "test-key",
		HTTPClient: &http.Client{Transport: rt},
	}

	res, err := c.TriageReview(context.Background(), conciergellm.TriageRequest{Text: "Good stay"})
	if err != nil {
		t.Fatal(err)
	}
	if res.Sentiment != "positive" {
		t.Errorf("expected positive, got %v", res.Sentiment)
	}

	// Test non-200
	c.APIKey = "wrong"
	_, err = c.TriageReview(context.Background(), conciergellm.TriageRequest{Text: "Hello"})
	if err == nil {
		t.Fatal("expected error for non-200")
	}

	// Test context cancel
	c.APIKey = "test-key"
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = c.TriageReview(ctx, conciergellm.TriageRequest{Text: "Hello"})
	if err == nil || !strings.Contains(err.Error(), "context canceled") {
		t.Fatalf("expected context canceled, got %v", err)
	}
}

func TestNewFromEnv(t *testing.T) {
	t.Setenv("CONCIERGE_LLM_BASE_URL", "")
	t.Setenv("CONCIERGE_LLM_MODEL", "")

	c := NewFromEnv()
	if _, ok := c.(*SyntheticClient); !ok {
		t.Errorf("expected SyntheticClient, got %T", c)
	}

	t.Setenv("CONCIERGE_LLM_BASE_URL", "http://localhost:8080")
	t.Setenv("CONCIERGE_LLM_MODEL", "llama3")
	t.Setenv("CONCIERGE_LLM_API_KEY", "secret")

	c2 := NewFromEnv()
	oc, ok := c2.(*OpenAICompatClient)
	if !ok {
		t.Fatalf("expected OpenAICompatClient, got %T", c2)
	}
	if oc.BaseURL != "http://localhost:8080" || oc.Model != "llama3" || oc.APIKey != "secret" {
		t.Errorf("unexpected config: %+v", oc)
	}
	if oc.HTTPClient.Timeout != 10*time.Second {
		t.Errorf("expected 10s timeout, got %v", oc.HTTPClient.Timeout)
	}
}
