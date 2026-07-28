package main

import "fmt"

// We'll train the SIMPLEST possible 2-layer network:
// 1 input -> 1 hidden neuron -> 1 output neuron
// This keeps every gradient a single number, so you can trace every step by hand.

func relu(x float64) float64 {
	return max(0, x)
}

func runLayer2(inputs , weights[]float64, bias float64)float64{
sum :=0.0
for i, input := range inputs{
	sum += weights[i]* input
	}
	return sum + bias
}
// derivative of ReLU: 1 if input was positive, 0 if it was negative (flat line = no slope)
func reluDerivative(x float64) float64 {
	if x > 0 {
		return 1
	}
	return 0
}

func main() {
	x := 2.0
	target := 10.0

	//Layer 1 (hidden layer): 1 neutron
	w1 := []float64{0.5, 0.2, 1}
	b1 := []float64{0, 0.3, 0}

	//Layer 2 (output layer): 1 neutron, takes Layer 1's output as its input
	w2 := []float64{0.8, 0.1, 0}
	b2 := 0.0

	learningRate := 0.01

	fmt.Printf("%-6s %-10s %-10s %-10s %-10s %-10s\n", "Round", "w1", "w2", "yPred", "loss", "")

	for round := 0; round < 21; round++{
		// ====== Forward pass =====
		z1_0 := x*w1[0] +b1[0] //layer 1 raw output (before activation)
		// z1 := runLayer1(w1, x, b1)//layer 1 raw output (before activation)
		z1_1 := x*w1[1] +b1[1] //layer 1 raw output (before activation)
		z1_2 := x*w1[2] + b1[2]

		a1 :=make([]float64, len(w1))
		a1[0] = relu(z1_0) //layer 1 activated outut -, Now layer 2's input
		a1[1] = relu(z1_1) //layer 1 activated outut -, Now layer 2's input
		a1[2] = relu(z1_2)
		

		// z2 := a1*w2 + b2 //layer 2 raw output (before activation)
		z2 := runLayer2(a1, w2, b2) //layer 2 raw output (before activation)


		yPred :=relu(z2) //final network output

		error := yPred - target
		loss := error * error

		if round%20 == 0 {
			fmt.Printf("%-6d %-10.4f %-10.4f %-10.4f %-10.4f\n", round, w1, w2, yPred, loss)
		}

		// =========== Backward  Pass ==========
		// Step 1: gradient is at the output layer first
		dL_dyPred := 2 * error
		dyPred_dz2 := reluDerivative(z2)
		dL_dz2 :=dL_dyPred * dyPred_dz2

		dL_dw2_0 := dL_dz2 * a1[0]//how much w2 contributed to the error
		dL_dw2_1 := dL_dz2 * a1[1]//how much w2 contributed to the error
		dL_dw2_2 := dL_dz2 * a1[2]

		dL_db2 := dL_dz2 *1

		// Step 2: propagate the error BACKWARD into layer 1
		// "how much did a1 (layer1's output) affect the final loss?"
		dL_da1_0 := dL_dz2 * w2[0] // <--- this is the key backprop step: uses w2
		dL_da1_1 := dL_dz2 * w2[1] // <--- this is the key backprop step: uses w2
		dL_da1_2 := dL_dz2 * w2[2]

		dL_dz1_1 := dL_da1_1 * reluDerivative(z1_1)
		dL_dz1_0 := dL_da1_0 * reluDerivative(z1_0)
		dL_dz1_2 := dL_da1_2 * reluDerivative(z1_2)
		dL_dw1_0 := dL_dz1_0 * x
		dL_dw1_1 := dL_dz1_1 * x
		dL_dw1_2 := dL_dz1_2*x


		dL_db1_0 :=dL_dz1_0 *1
		dL_db1_1 :=dL_dz1_1 *1
		dL_db1_2 := dL_dz1_2 * 1


		// ---------- UPDATE ALL WEIGHTS ----------
		w2[0] = w2[0] - learningRate*dL_dw2_0
		w2[1] = w2[1] - learningRate*dL_dw2_1
		w2[2] = w2[2] - learningRate*dL_dw2_2
		b2 = b2 - learningRate*dL_db2
		w1[0] = w1[0] - learningRate*dL_dw1_0
		w1[1] = w1[1] - learningRate*dL_dw1_1
		w1[2] =w1[2] - learningRate*dL_dw1_2

		b1[0] = b1[0] - learningRate*dL_db1_0	
		b1[1] = b1[1] - learningRate*dL_db1_1	
		b1[2] = b1[2] - learningRate*dL_db1_2

	}
	//  Final Check
		z1_0 := x *w1[0] + b1[0]
		z1_1 := x *w1[1] + b1[1]
		z1_2 := x *w1[2] + b1[2]
		

		a1 :=[]float64{ relu(z1_0), relu(z1_1), relu(z1_2)}
		// z2_0 := a1[0]*w2[0] +b2
		// z2_1 := a1[1]*w2[1] + b2
		z2 := runLayer2(a1, w2, b2)
		yPred := relu(z2)

		fmt.Printf("\nFinal: w1=%.4f b1=%.4f w2=%.4f b2=%.4f\n", w1, b1, w2, b2)
	fmt.Printf("Final prediction for x=2: %.4f (target 10)\n", yPred)

}
