package main

import (
	"fmt"
	"strings"
)

// Tokenizer holds the vocabulary in both directions
type Tokenizer struct {
	wordToID map[string]int
	idToWord map[int]string
}

// New Tokenizer builds a vocabulary from a chunk of training text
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

// Encode turns text into a slice of token IDs
func (t *Tokenizer) Encode(text string) []int {
	words := strings.Fields(strings.ToLower(text))
	ids := make([]int, 0, len(words))
	for _, w := range words {
		id, exists := t.wordToID[w]
		if !exists {
			ids = append(ids, -1) // -1 = unknown token
			continue
		}
		ids = append(ids, id)
	}
	return ids
}

// Decode turns token IDs into text back
func (t *Tokenizer) Decode(ids []int) string {
	words := make([]string, 0, len(ids))
	for _, id := range ids {
		w, exists := t.idToWord[id]
		if !exists {
			words = append(words, "<UNK>")
			continue
		}
		words = append(words, w)
	}
	return strings.Join(words, " ")
}
func main() {

	tok := NewTokenizer("the young cat sat on the mat the dog sat too while some cats watched from afar")

	fmt.Println("Vocabulary:  ", tok.wordToID)
	fmt.Println("Vocabulary Size", len(tok.idToWord))

	encoded := tok.Encode("the young cat sat")
	fmt.Println("Encoded 'the young cat sat': ", encoded)

	decoded := tok.Decode(encoded)
	fmt.Println("Decoded back: ", decoded)

	//Try a word not in the vocubulary
	unknownEncoded := tok.Encode("the bird sat")
	fmt.Println("Encoded 'the bird sat': ", unknownEncoded)
	unknownDecoded :=tok.Decode(unknownEncoded)
	fmt.Println("Decoded back:  ", unknownDecoded)

	//Task 21
	t21 := tok.Encode("zzquorb flibbernaut whompus")
	fmt.Println("Encoded task 21's: 'zzquorb flibbernaut whompus': ", t21)
	fmt.Println("Decoded task 21's: 'zzquorb flibbernaut whompus': ", tok.Decode(t21))



}
