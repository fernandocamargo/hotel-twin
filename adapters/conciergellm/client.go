// Package conciergellm provides the llm client.
package conciergellm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"strings"
	"time"

	conciergellm "example.com/hotel-twin/services/concierge-llm"
	"github.com/everything-dies/mechanization-takes-command/platform"
)

var _ conciergellm.Client = (*SyntheticClient)(nil)
var _ conciergellm.Client = (*OpenAICompatClient)(nil)

type SyntheticClient struct{}

func (s *SyntheticClient) TriageReview(ctx context.Context, req conciergellm.TriageRequest) (conciergellm.TriageResult, error) {
	if err := ctx.Err(); err != nil {
		return conciergellm.TriageResult{}, err
	}

	text := strings.ToLower(req.Text)
	res := conciergellm.TriageResult{
		Sentiment: "neutral",
		Category:  "general",
		Priority:  "normal",
		Summary:   req.Text,
	}

	if runes := []rune(res.Summary); len(runes) > 50 {
		res.Summary = string(runes[:47]) + "..."
	}

	switch {
	case strings.Contains(text, "billing") || strings.Contains(text, "charge") || strings.Contains(text, "refund") || strings.Contains(text, "invoice"):
		res.Sentiment = "negative"
		res.Category = "billing"
		res.Priority = "high"
	case strings.Contains(text, "clean") || strings.Contains(text, "housekeep") || strings.Contains(text, "towel") || strings.Contains(text, "sheet"):
		res.Category = "housekeeping"
	case strings.Contains(text, "staff") || strings.Contains(text, "service") || strings.Contains(text, "rude") || strings.Contains(text, "wait") || strings.Contains(text, "slow"):
		res.Sentiment = "negative"
		res.Category = "service"
		if strings.Contains(text, "rude") || strings.Contains(text, "slow") {
			res.Priority = "high"
		}
	case strings.Contains(text, "great") || strings.Contains(text, "excellent") || strings.Contains(text, "helpful") || strings.Contains(text, "spotless") || strings.Contains(text, "amazing"):
		res.Sentiment = "positive"
		res.Category = "general"
		res.Priority = "normal"
	}

	return res, nil
}

type OpenAICompatClient struct {
	BaseURL        string
	Model          string
	APIKey         string
	LocalitySecret []byte
	HTTPClient     *http.Client
}

func (c *OpenAICompatClient) TriageReview(ctx context.Context, req conciergellm.TriageRequest) (conciergellm.TriageResult, error) {
	if err := ctx.Err(); err != nil {
		return conciergellm.TriageResult{}, err
	}

	sysMsg := "You are a hotel review triaging assistant. Analyze the review and output only JSON with keys: 'sentiment' (positive, negative, neutral), 'category' (billing, housekeeping, service, general), 'priority' (high, normal, low), 'summary' (brief 1-sentence)."

	chatReq := OpenAIChatRequest{
		Payload: OpenAIRequestPayload{
			Messages: []Message{
				{Role: "system", Content: sysMsg},
				{Role: "user", Content: req.Text},
			},
		},
	}

	caps := []Capability[OpenAIChatRequest]{
		WithModel(c.Model),
		WithTemperature(0),
	}
	if len(c.LocalitySecret) > 0 {
		if tenant, ok := platform.TenantFromContext(ctx); ok && tenant != "" {
			caps = append(caps, WithTenantLocalityKey(c.LocalitySecret, tenant, req.ReviewID, "concierge-triage", sysMsg))
		}
	}
	builder := NewRequestBuilder(caps...)

	if err := builder.Build(&chatReq, c.Model); err != nil {
		return conciergellm.TriageResult{}, err
	}

	body, err := json.Marshal(chatReq.Payload)
	if err != nil {
		return conciergellm.TriageResult{}, err
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(c.BaseURL, "/")+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return conciergellm.TriageResult{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	if c.APIKey != "" {
		httpReq.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	for k, v := range chatReq.Headers {
		for _, val := range v {
			httpReq.Header.Add(k, val)
		}
	}

	client := c.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}

	resp, err := client.Do(httpReq)
	if err != nil {
		return conciergellm.TriageResult{}, err
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return conciergellm.TriageResult{}, errors.New("unexpected status code")
	}

	limitedReader := io.LimitReader(resp.Body, 1<<20)
	respBytes, err := io.ReadAll(limitedReader)
	if err != nil {
		return conciergellm.TriageResult{}, err
	}

	type Choice struct {
		Message struct {
			Content string `json:"content"`
		} `json:"message"`
	}

	type Response struct {
		Choices []Choice `json:"choices"`
	}

	var chatResp Response
	if err := json.Unmarshal(respBytes, &chatResp); err != nil {
		return conciergellm.TriageResult{}, err
	}

	if len(chatResp.Choices) == 0 {
		return conciergellm.TriageResult{}, errors.New("no choices returned")
	}

	content := strings.TrimSpace(chatResp.Choices[0].Message.Content)
	if strings.HasPrefix(content, "```json") {
		content = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(strings.TrimPrefix(content, "```json")), "```"))
	} else if strings.HasPrefix(content, "```") {
		content = strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(strings.TrimPrefix(content, "```")), "```"))
	}

	var result conciergellm.TriageResult
	if err := json.Unmarshal([]byte(content), &result); err != nil {
		return conciergellm.TriageResult{}, err
	}

	result.Sentiment = strings.ToLower(result.Sentiment)
	result.Category = strings.ToLower(result.Category)
	result.Priority = strings.ToLower(result.Priority)

	if result.Sentiment == "" {
		result.Sentiment = "neutral"
	}
	if result.Category == "" {
		result.Category = "general"
	}
	if result.Priority == "" {
		result.Priority = "normal"
	}

	return result, nil
}

func NewFromEnv() conciergellm.Client {
	baseURL := os.Getenv("CONCIERGE_LLM_BASE_URL")
	model := os.Getenv("CONCIERGE_LLM_MODEL")
	apiKey := os.Getenv("CONCIERGE_LLM_API_KEY")

	if baseURL != "" && model != "" {
		var localitySecret []byte
		if secret := os.Getenv("CONCIERGE_LLM_LOCALITY_SECRET"); secret != "" {
			localitySecret = []byte(secret)
		}
		return &OpenAICompatClient{
			BaseURL:        baseURL,
			Model:          model,
			APIKey:         apiKey,
			LocalitySecret: localitySecret,
			HTTPClient: &http.Client{
				Timeout: 10 * time.Second,
			},
		}
	}
	return &SyntheticClient{}
}
