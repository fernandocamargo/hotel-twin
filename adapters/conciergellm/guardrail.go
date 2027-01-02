package conciergellm

import (
	"context"
	"fmt"
	"unicode/utf8"

	conciergellm "example.com/hotel-twin/services/concierge-llm"
	"github.com/everything-dies/mtc-sim/eval"
)

// TriageGuardrail returns an online guardrail enforcing LLM output validity.
func TriageGuardrail() eval.Guardrail[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}] {
	return eval.NewGuardrail[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}](
		eval.OutputCheck[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}]("valid_sentiment", func(_ conciergellm.TriageRequest, res conciergellm.TriageResult) (bool, string) {
			switch res.Sentiment {
			case "positive", "negative", "neutral":
				return true, ""
			default:
				return false, fmt.Sprintf("invalid sentiment: %q", res.Sentiment)
			}
		}),
		eval.OutputCheck[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}]("valid_category", func(_ conciergellm.TriageRequest, res conciergellm.TriageResult) (bool, string) {
			switch res.Category {
			case "billing", "housekeeping", "service", "general":
				return true, ""
			default:
				return false, fmt.Sprintf("invalid category: %q", res.Category)
			}
		}),
		eval.OutputCheck[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}]("valid_priority", func(_ conciergellm.TriageRequest, res conciergellm.TriageResult) (bool, string) {
			switch res.Priority {
			case "high", "normal", "low":
				return true, ""
			default:
				return false, fmt.Sprintf("invalid priority: %q", res.Priority)
			}
		}),
		eval.OutputCheck[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}]("non_empty_summary", func(_ conciergellm.TriageRequest, res conciergellm.TriageResult) (bool, string) {
			if res.Summary == "" {
				return false, "summary is empty"
			}
			if utf8.RuneCountInString(res.Summary) > 200 {
				return false, fmt.Sprintf("summary too long (%d runes)", utf8.RuneCountInString(res.Summary))
			}
			return true, ""
		}),
	)
}

// GuardrailClient wraps a Client with TriageGuardrail.
type GuardrailClient struct {
	inner conciergellm.Client
	g     eval.Guardrail[conciergellm.TriageRequest, conciergellm.TriageResult, struct{}]
}

// NewGuardrailClient creates a new client wrapped with the TriageGuardrail.
func NewGuardrailClient(inner conciergellm.Client) *GuardrailClient {
	return &GuardrailClient{
		inner: inner,
		g:     TriageGuardrail(),
	}
}

// TriageReview evaluates the wrapped client and applies the guardrail.
func (c *GuardrailClient) TriageReview(ctx context.Context, req conciergellm.TriageRequest) (conciergellm.TriageResult, error) {
	res, err := c.inner.TriageReview(ctx, req)
	if err != nil {
		return res, err
	}

	passed, results := c.g.Check(ctx, req, res, struct{}{})
	if !passed {
		for _, r := range results {
			if !r.Passed {
				return conciergellm.TriageResult{}, fmt.Errorf("guardrail failed [%s]: %s", r.Dimension, r.Reason)
			}
		}
	}

	return res, nil
}
