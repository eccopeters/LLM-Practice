package main

import "fmt"

func main(){
	// Input Number
	input := 2.0
	// Target Score
	target := -5.0

	//random guesses; that is: weights and biases
	w := 1.0
	b:= 0.0

	//learning rate
	learningRate := 0.01

fmt.Printf("Current Learning Rate: %f\n", learningRate)
fmt.Printf("%-6s %-10s %-10s %-10s %-10s\n", "Round", "w", "b", "y_pred", "loss")


for round :=0; round <50; round++{
	//      --   Forward Pass   ---

	yPred := w *input + b

	//   -- -  Loss (square error)  ---
	error := yPred - target
	loss := error*error

	// Print the progress every few rounds so we can watch it converge
	if round%5 == 0 || round ==49{
		fmt.Printf("%-6d %-10.4f %-10.4f %-10.4f %-10.4f\n", round, w, b, yPred, loss)
	}

	//  --- Finding the gradients (Using Chain Rule) --
	dLdw := 2 * error  * input
	dLdb := 2 * error * 1

	// --Gradient descent update --
	w  =  w - learningRate*dLdw
	b = b -learningRate*dLdb

}

fmt.Println("\nFinal weights:")
	fmt.Printf("w = %.4f, b = %.4f\n", w, b)
	fmt.Printf("Final prediction for x=2: %.4f (target was 10)\n", w*input+b)

}