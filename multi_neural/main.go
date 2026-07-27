package main

import "fmt"

func main() {
	//Two or more training examples now

	xs := []float64{2.0, 3.0, 5.0}
	targets := []float64{10.0, 4.0,1}

	w := 1.0
	b := 0.0

	learningRate := 0.01

	for round := 0; round < 8000; round++ {
		var sumDLdw, sumDLdb, totalLoss float64

		for i := 0; i < len(xs); i++ {
			x := xs[i]
			target := targets[i]

			yPred := x*w + b
			error := yPred - target
			loss := error * error

			dLdw := 2 * error * x
			dLdb := 2 * error * 1

			sumDLdw += dLdw
			sumDLdb += dLdb
			totalLoss+=loss

		}
		avgDLdw := sumDLdw / float64(len(xs))
		avgDLdb := sumDLdb / float64(len(xs))

		w = w - learningRate*avgDLdw
		b = b - learningRate*avgDLdb

		if round%5 == 0 {
			fmt.Printf("Round %d | w=%.4f b=%.4f totalLoss=%.4f\n", round, w, b, totalLoss)
		}
	}
	fmt.Printf("\nFinal: w=%.4f b=%.4f\n", w, b)
	fmt.Printf("Prediction for x=2: %.4f (target 10)\n", w*2+b)
	fmt.Printf("Prediction for x=3: %.4f (target 4)\n", w*3+b)
	fmt.Printf("Prediction for x=5: %.4f (target 4)\n", w*5+b)


}
