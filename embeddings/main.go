package main

import (
	"fmt"
	"strings"
)

type Tokenizer struct {
	wordToID map[string]int
	idToWord map[int]string
}

func NewTokenizer(trainingText string) *Tokenizer {
	t := &Tokenizer{
		wordToID: make(map[string]int),
		idToWord: make(map[int]string),
	}
	words := strings.Fields(strings.ToLower(trainingText))
	nextID := 0
	for _, w := range words {
		if _, exists := t.wordToID[w]; !exists {
			t.wordToID[w] = nextID
			t.idToWord[nextID] = w
			nextID++
		}
	}
	return t
}

func (t *Tokenizer) Encode(text string) []int {
	words := strings.Fields(strings.ToLower(text))
	ids := make([]int, 0, len(words))
	for _, w := range words {
		if id, exists := t.wordToID[w]; exists {
			ids = append(ids, id)
		} else {
			ids = append(ids, -1)
		}
	}
	return ids
}

// ---- Embedding table ----
// Just a matrix: one row per token ID, each row is that token's vector.
type EmbeddingTable struct {
	vectors [][]float64 //vectors[tokenID ] =that token's vector
	dim     int
}

// NewEmbeddingTable creates random small vectors for each vocab entry.
// In a REAL network these numbers start random and get adjusted by training,
// exactly like the weights in your neuron code did.
func NewEmbeddingTable(vocabSize, dim int, seed func(tokenID, d int) float64) *EmbeddingTable {
	e := &EmbeddingTable{vectors: make([][]float64, vocabSize), dim: dim}
	for id := 0; id < vocabSize; id++ {
		vec := make([]float64, dim)
		for d := 0; d < dim; d++ {
			vec[d] = seed(id, d)
		}
		e.vectors[id] = vec
	}
	return e
}
 

func (e *EmbeddingTable) Lookup(tokenID int) []float64 {
	if tokenID < 0 || tokenID >= len(e.vectors) {
		return make([]float64, e.dim) // unknown token -> zero vector
	}
	return e.vectors[tokenID]
}
 
func similarity(vecA, vecB []float64) float64 {
	sum := 0.0
	for i, value := range vecA {
		diff := value - vecB[i]
		sum += diff * diff
	}
	return sum
}

func main() {
	tok := NewTokenizer("the cat sat on the mat the dog sat too")
	fmt.Println("Vocabulary:", tok.wordToID)
 
	vocabSize := len(tok.wordToID)
	dim := 3 // each token becomes a 3-number vector, for easy reading
 
	// Hand-craft the vectors here (in real training, these start random and get learned)
	table := NewEmbeddingTable(vocabSize, dim, func(tokenID, d int) float64 {
		// Just some illustrative fixed values per token/dimension
		handcrafted := map[int][]float64{
			tok.wordToID["cat"]: {0.9, 0.1, -0.3},
			tok.wordToID["dog"]: {0.8, 0.2, -0.4},
			tok.wordToID["mat"]: {-0.5, 0.9, 0.6},
			tok.wordToID["the"]: {0.0, 0.0, 0.0},
			tok.wordToID["sat"]: {0.2, -0.6, 0.1},
			tok.wordToID["on"]:  {0.1, 0.1, 0.1},
			tok.wordToID["too"]: {0.05, 0.05, 0.05},
		}
		return handcrafted[tokenID][d]
	})
 
	sentence := "the cat sat on the mat dog"
	ids := tok.Encode(sentence)
	fmt.Println("\nToken IDs:", ids)
 
	fmt.Println("\nEmbeddings for each token:")
	for i, id := range ids {
		word := tok.idToWord[id]
		vec := table.Lookup(id)
		fmt.Printf("  %-5s (id=%d) -> %v\n", word, id, vec)
		_ = i
	}


	//Check the similarity between cat and dog
	fmt.Println("\nThe similarity between 'cat and dog': ", similarity(table.Lookup(tok.Encode("dog")[0]), table.Lookup(tok.Encode("cat")[0])))
	fmt.Println("\nThe similarity between 'mat and dog': ", similarity(table.Lookup(tok.Encode("dog")[0]), table.Lookup(tok.Encode("mat")[0])))
	fmt.Println("\nThe similarity between 'cat and mat': ", similarity(table.Lookup(tok.Encode("mat")[0]), table.Lookup(tok.Encode("cat")[0])))


}
