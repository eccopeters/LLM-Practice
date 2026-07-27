package main

import "fmt"

// dot computes the dot product of two equal length slices
func dot(a, b []float64) float64 {
	sum := 0.0
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

func relu(x float64	) float64{
	return max(0, x)
}

func main() {
	x := []float64{1, 2, 3}

	weights := [][]float64{
		{0.5, -0.2, 0.1}, //neutron 1's weight
		{0.0, 0.3, -0.4}, //neutron 2 s weight
		{1.0, 1.0, 1.0}, //neutron 3's weight
	}
	biases := []float64{0.1, 0.2, 0}

	fmt.Println("The total length of the weights: ", len(weights))
	//Forward Passes through the whole layer
	outputs := make([]float64, len(weights))
	activatedOutputs := make([]float64, len(weights))

	for i, neutronWeights := range weights{
		outputs[i] = dot(x, neutronWeights)+biases[i]
		activatedOutputs[i] = relu(outputs[i])
	}
	fmt.Println("Layer outputs (before activation): ")
	for i, out := range outputs {
		fmt.Printf("  neuron%d_output = %.4f\n", i+1, out)
	}

	fmt.Println("Layer outputs (after activation): ")
	for i, out := range activatedOutputs {
		fmt.Printf("  neuron%d_output = %.4f\n", i+1, out)
	}

}
