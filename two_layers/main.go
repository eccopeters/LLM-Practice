package main

import "fmt"

// find the dot multiplication
func dot(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

// activation function
func relu(x float64) float64 {
	return max(0, x)
}

// runLayer computes one layer's forward pass: for each neuron (row of weights),
// take the dot product with the inputs, add that neuron's bias, then apply ReLU.
func runLayer(inputs []float64, weights [][]float64, biases []float64) []float64 {
	outputs := make([]float64, len(weights))
	for i, neuronWeights := range weights {
		raw := dot(inputs, neuronWeights) + biases[i]
		outputs[i] = relu(raw)
	}
	return outputs
}

func main() {
	x := []float64{1.0, 2.0, 3.0}

	// -- Layer 1: 3 inputs -> 3 neurons --
	layer1Weights := [][]float64{
		{0.5, -0.2, 0.1},
		{0.0, 0.3, -0.4},
		{1.0, 1.0, 1.0},
	}
	layer1Biases := []float64{0.1, 0.2, 0.0}
	layer1Out := runLayer(x, layer1Weights, layer1Biases)

	fmt.Println("Layer 1 output:", layer1Out)

	// --- Layer 2: 3 inputs (Layer 1's output) -> 2 neurons ---
	// Each of these 2 neurons needs exactly 3 weights, since Layer 1 hands it 3 numbers.
	layer2Weights :=[][]float64{
		{0.2, 0.4, -0.1},
		{-0.3, 0.1, 0.2},
		{1.0, 1.0, 1.0},
	}
	layer2Biases := []float64{0.05, -0.05, 0.0}

	layer2Out := runLayer(layer1Out, layer2Weights, layer2Biases)
	fmt.Println("Layer 2 output (final network output):", layer2Out)
}
