package main

import (
	"fmt"
	"math"

)

func dot(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// softmax converts a slice of raw scores into probabilities that sum to 1
func softmax(scores []float64) []float64 {
	// subtract max for numerical stability (standard practice, doesn't change the result)
	maxScore := scores[0]
	for _, s := range scores {
		if s > maxScore {
			maxScore = s
		}
	}
	exps := make([]float64, len(scores))
	sumExp := 0.0

	for i, s := range scores {
		exps[i] = math.Exp(s - maxScore)
		sumExp += exps[i]
	}
	probs := make([]float64, len(scores))
	for i, e := range exps {
		probs[i] = e / sumExp
	}
	return probs
}

// attention computes one word's output as a weighted blend of all words' Values,
// where the weights come from comparing this word's Query against every word's Key.
func attention(myQuery []float64, allKeys [][]float64, allValues [][]float64) []float64 {
	scores := make([]float64, len(allKeys))
	//Step 1: Score myQuery against every key
	for i, key := range allKeys {
		scores[i] = dot(myQuery, key)
	}

	// Step 2: Turn scores into weights (proabilities) via softmax
	weights := softmax(scores)
	fmt.Println("attention weights: ", weights)

	//Step 3: Blend allValues together, using those weigths
	dim := len(allValues[0])
	output := make([]float64, dim)

	for i, value := range allValues {
		for d := 0; d<dim; d++{
			output[d] += weights[i]*value[d]
		}
	}
	return output

}

func main(){
	words := []string{"cat", "sat", "mat", "dog"}

		// For simplicity, we'll use each word's EMBEDDING directly as its Query, Key, AND Value.
	// (In a real transformer, Q/K/V are each produced by separate learned weight matrices
	// applied to the embedding -- we're skipping that step here to isolate the attention idea itself.)

	embeddings := map[string][]float64{
		"cat": {0.9, 0.1, -0.3},
		"sat": {0.2, -0.6, 0.1},
		"mat": {-0.5, 0.9, 0.6},
		"dog": {0.8, 0.2, -0.4},
	}

	var keys, values [][]float64
	for _, w := range words{
		keys = append(keys, embeddings[w])
		values = append(values, embeddings[w])
	}

	fmt.Println("Sentence: cat sat mat dog")
	for _, w := range words{
		fmt.Printf("\nComputing attention output for word: %q\n", w)
		query := embeddings[w]
		output :=attention(query, keys, values)
		fmt.Printf("output vector: %v\n", output)
	}
}