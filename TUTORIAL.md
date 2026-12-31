# Learning about neural nets with neural2d-j

You'll train a tiny net, work out by hand what it does, and then break it in instructive ways. You don't need to know anything about neural nets. You do need to have [compiled the program](BUILDING.md).

Run all commands from the top directory of the project. Make a place to experiment (git ignores it), and a shortcut:

    mkdir -p play
    cp examples/* play/
    n2d() { java -cp neural2d-j/target/neural2d-j-0.1.0.1-SNAPSHOT.jar:jgl/target/jgl-2.4b4.jar neural2d.Neural2D "$@"; }

The results in this tutorial were measured with this program, but yours may differ a little.

## Part 1: Your first net

### The problem

The net has to learn XOR: are two inputs different? We use 1 for true and -1 for false. Look at `play/xor-samples.txt`. It has a line for every case: the two inputs, a bar, and the output we want (the *target*).

| Input 1 | Input 2 | Target |
|---|---|---|
| -1 | -1 | -1 |
| -1 | 1 | 1 |
| 1 | -1 | 1 |
| 1 | 1 | -1 |

### The net

Look at `play/xor-net.xml`. It describes three layers of neurons: 2 inputs, 4 hidden neurons, and 1 output. Make two changes:

1. Change the size of the hidden layer from `1x4` to `1x2`, so there's less to calculate later.
2. Add `<seed>1</seed>` below `<trainingParams>`. The net starts with random weights, and the seed makes them the same every time.

### Train it

    n2d train play/xor-net.xml play/xor-samples.txt play/xor-trained.xml --log play/xor.csv

It should end with something like this, between lines with the date and time:

    Solved!
    Best pass 672: training error = 3.1462589313277636E-4
    Saving weights...

A *pass* is one trip through all samples. After each sample, the net changed its weights a little to make its output better. Nobody told it how to calculate XOR.

Now see what it answers:

    n2d run play/xor-trained.xml play/xor-samples.txt

The outputs are near the targets, but not equal: about -0.98 instead of -1. Training stopped when the average error was below `errorThreshold`.

### Look inside

Everything the net learned is in `play/xor-trained.xml`, under `<weights>`. There are nine numbers, in the same layout as these tables. Rounded, they are:

| To | bias | from input 1 | from input 2 |
|---|---|---|---|
| hidden 1 | -1.47 | 1.63 | -1.63 |
| hidden 2 | -1.37 | -1.54 | 1.54 |

| To | bias | from hidden 1 | from hidden 2 |
|---|---|---|---|
| output | 2.26 | 2.55 | 2.56 |

Each neuron does the same simple thing: multiply each input by its weight, add them up, add the bias, and put the sum through a *transfer function*. Here that's `tanh`, which squeezes any number into the range -1 to 1.

For the inputs -1 and -1:

    hidden 1 = tanh(-1.47 + 1.63 * -1 - 1.63 * -1) = tanh(-1.47) = -0.90
    hidden 2 = tanh(-1.37 - 1.54 * -1 + 1.54 * -1) = tanh(-1.37) = -0.88
    output   = tanh( 2.26 + 2.55 * -0.90 + 2.56 * -0.88) = tanh(-2.29) = -0.98

**Exercise 1.** Do the same for the other three cases. Then describe in words when each hidden neuron is positive. How does the output neuron combine them?

<details><summary>Answer</summary>

Hidden 1 is positive only if the inputs are exactly (1, -1). Hidden 2 is positive only if they are exactly (-1, 1). So each hidden neuron detects one of the two cases in which the inputs differ. The output is positive when either of them is, and negative when neither case was detected.

With another seed, the net may find another solution.
</details>

### See it

If you have a screen, look at the net itself, and then at its answers (press Enter in the terminal to go on):

    n2d run play/xor-trained.xml play/xor-samples.txt --model
    n2d run play/xor-trained.xml play/xor-samples.txt --plot

The plot shows the output as the height, for all inputs from -1 to 1. The net only saw the four corners. It made up everything in between. Add `--plot` when you train to see the surface bend into shape.

### How it learns

For each sample, the program does this:

1. **Feed forward.** Calculate the output, as you just did.
2. **Measure the error.** This is half the squared difference between target and output, averaged over the outputs. An output of 0 for a target of 1 has an error of 0.5.
3. **Propagate back.** For each weight, work out whether the error would go up or down if the weight were a bit larger, and how fast. That slope is called the *gradient*. The output neuron's share of the blame is passed back to the hidden neurons through the same weights.
4. **Take a step.** Move each weight a little in the direction that lowers the error. The *learning rate*, `eta`, sets how large the step is.

In the code, these are `feedForward`, `calcGradient` (in `OutputNeuron.java` and `HiddenNeuron.java`) and `updateInputWeights`. The others are in `NeuronImpl.java`.

Open `play/xor.csv` in a spreadsheet and plot `train_error` against `pass`. Is progress steady?

## Part 2: Experiments with XOR

For each exercise, start with a fresh copy, and predict the result before you train:

    cp examples/xor-net.xml play/net.xml
    n2d train play/net.xml play/xor-samples.txt play/out.xml --log play/log.csv --force

Set `maxPasses` to 3000, so that failures don't take long. One run can be lucky, so repeat it with other seeds.

**Exercise 2: What are hidden layers for?** Remove everything from `<layers>` to `</layers>`, and change the output's `<from>` to `input`. Can the net still learn XOR? Then make a copy of the samples, and change the targets so that they are 1 only if *both* inputs are 1 (AND). Can it learn that?

<details><summary>Answer</summary>

It never learns XOR. The error stays at 0.5, which means the net answers about 0 to everything. AND is easy: fewer than 300 passes.

Draw the four cases as points on paper. A single neuron can only draw one straight line, with positive answers on one side. One line separates AND, but no line separates XOR. In Part 1, each hidden neuron drew its own line.
</details>

**Exercise 3: How many hidden neurons?** Restore the hidden layer, and try 1, 2, 3, 4 and 8 neurons. Use several seeds for each.

<details><summary>Answer</summary>

We solved this many of 100 seeds within 3000 passes:

| Hidden neurons | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| Solved | 0 | 79 | 100 | 100 | 100 |

One isn't enough. Two are, as you saw, but with an unlucky start (such as seed 12) the net gets stuck: every small step makes things worse, although a better solution exists elsewhere. That's a *local minimum*. Extra neurons give it more ways out.
</details>

**Exercise 4: How fast should it learn?** Set `dynamicEta` to `false`, so that the learning rate stays as you set it. Try an `eta` of 0.001, 0.01, 0.1, 0.5 and 1.

<details><summary>Answer</summary>

With 6 seeds each:

| `eta` | Solved | Passes needed |
|---|---|---|
| 0.001 | 0 | more than 3000 |
| 0.01 | 6 | 1518 to 2911 |
| 0.1 | 5 | 256 to 338 |
| 0.5 | 6 | 232 to 316 |
| 1 | 1 | 363 |

Small steps are safe but slow. Steps that are too large jump past the solution, and may push the sums so far from 0 that `tanh` is nearly flat. Then the gradient is nearly 0, and learning stops.

Set `dynamicEta` to `true` again with an `eta` of 0.01, and look at the `eta` column in the log. It rises while the error falls, and drops when the error jumps up.
</details>

**Exercise 5: Momentum.** Keep `dynamicEta` at `false` and `eta` at 0.01. Try an `alpha` of 0, 0.5 and 0.9. This adds a part of the previous step to each step, like a ball rolling downhill.

<details><summary>Answer</summary>

With 6 seeds each: 0 didn't quite get there in 3000 passes, 0.5 took 1518 to 2911, and 0.9 took 338 to 609. Steps in the same direction add up. With 0.9 they can grow to about 10 times their size, so it's much like a larger `eta`. What do you expect from 0.9 with an `eta` of 0.1?
</details>

**Exercise 6: Does the transfer function matter?** Set `dynamicEta` back to `true`. Change the `<tf>` of the hidden layer to `identity`, which passes on the sum unchanged. Then try `logistic`, `gaussian` and `ramp`.

<details><summary>Answer</summary>

With `identity` the net can't learn XOR, just as in exercise 2. Sums of sums are only sums, so the hidden layer adds nothing. Nets need a transfer function that bends.

The others do bend. With 5 seeds each, `gaussian` solved all 5, in 274 to 355 passes. `ramp` solved 3, and got stuck twice: it's completely flat outside -1 to 1, so there the gradient is 0. `logistic` solved only 2 within 3000 passes, and both took more than 2600. Its slope is at most a quarter of that of `tanh`, so it learns more slowly.
</details>

## Part 3: Recognizing digits

XOR has only four cases, and the net saw them all. The point of a net is to handle cases it has *never* seen.

`play/noisy-digits-samples.txt` has 200 images of digits, 7 rows by 5 columns. Look at a few. Each pixel had a 12% chance of being flipped. The net has 10 outputs, one per digit, and the largest one is its answer.

    n2d train play/noisy-digits-net.xml play/noisy-digits-samples.txt play/noisy-trained.xml --log play/noisy.csv --force

`testFraction` holds back a quarter of the samples. The net never trains with them, so they are a fair exam. Plot `train_error` and `test_error` against `pass` in one chart.

**Exercise 7: Memorizing or understanding?** Set `errorThreshold` to 0, so that the net trains for all 150 passes. Try a `testFraction` of 0.25, 0.5, 0.8 and 0.9. The more you hold back, the fewer examples it learns from. Compare the training error with the test error.

<details><summary>Answer</summary>

After 150 passes, with 3 seeds each:

| Held back | Trained with | Training error | Test error | Test accuracy |
|---|---|---|---|---|
| 0.25 | 150 | 0.00005 | 0.007 to 0.012 | 96 to 98% |
| 0.5 | 100 | 0.00006 | 0.010 to 0.017 | 96 to 99% |
| 0.8 | 40 | 0.0001 | 0.030 to 0.037 | 94 to 96% |
| 0.9 | 20 | 0.0002 | 0.041 to 0.060 | 85 to 91% |

The training error is always close to 0, so it says nothing about how good the net is. With few examples, the net memorizes their noise too. That's *overfitting*, and the gap between the two errors shows it.
</details>

**Exercise 8: Where should neurons look?** Each hidden neuron only sees a 3x3 patch of the image, because of `<radius rectangular="true">1x1</radius>`. Try `0x0`, which is a single pixel. Then remove the radius, so that each neuron sees the whole image. The program prints the number of connections when it starts.

<details><summary>Answer</summary>

| Each neuron sees | Connections | Test accuracy, 3 seeds |
|---|---|---|
| 1 pixel | 1690 | 94 to 100% |
| 3x3 patch | 2538 | 96 to 98% |
| whole image | 6450 | 96 to 100% |

(With `errorThreshold` 0 and `testFraction` 0.25.) There's no clear winner: these digits are so simple that the output layer can do most of the work. The patches need far fewer connections than the whole image, which matters more for large images.

Try to make the problem harder until it does make a difference. For example, shift some of the digits by a pixel.
</details>

**Exercise 9: Keeping weights small.** Use a `testFraction` of 0.8, and add `<lambda>1</lambda>`. This pulls all weights toward 0, which is meant to prevent overfitting. Try 10 and 100 as well. Does it help?

<details><summary>Answer</summary>

Not here. The training error rises, as you'd expect, but the test error doesn't fall. It goes from 0.030 to 0.037 without `lambda`, to 0.033 to 0.042 with 1, and 0.058 to 0.067 with 10. With 100 the net learns nothing, and gets about 8% correct, no better than guessing.

Not every technique helps with every problem. That's why you measure on held-back samples.
</details>

## Part 4: Projects

**Exercise 10: Teach it a letter.** Draw the letter A in 7 rows of 5 pixels, and add it to `play/digits-samples.txt`. You'll need an 11th output, so add a target to *all* samples, and change the output size in `play/digits-net.xml`. Then remove some pixels from a digit, and use `run` to see what the net makes of it.

**Exercise 11: A filter made by hand.** Add a layer to a digits net that detects vertical lines, between the input and the hidden layer:

    <layer>
      <name>edges</name>
      <size>7x5</size>
      <from>input</from>
      <convolve rows="3" cols="3">
        -1 2 -1
        -1 2 -1
        -1 2 -1
      </convolve>
    </layer>

Change the hidden layer's `<from>` to `edges`. Each neuron in `edges` applies the same nine weights to its own 3x3 patch, and training doesn't change them. Use `--model` to check that the layers are connected as you intended. Which digits would be hard to tell apart with only this filter? Check your guess.

**Exercise 12: Your own problem.** Pick something with a few numbers as input and an answer you can check, such as whether a point lies inside a circle. Scale the inputs to about -1 to 1. Make a few hundred samples, one per line (a spreadsheet can write them if you save the bar as a column of its own), hold back a quarter, and find the smallest net that does well.

## Words to know

| Word | Meaning | In the program |
|---|---|---|
| Weight | How strongly one neuron affects another | a number in `<layerWeights>` |
| Bias | A constant added to a neuron's sum | the first number of each line in `<layerWeights>` |
| Transfer function | Bends the sum into the output | `<tf>` |
| Gradient | How the error reacts to a small change | `calcGradient` |
| Learning rate | Size of the steps | `eta` |
| Momentum | Part of the previous step that is added | `alpha` |
| Pass, or epoch | One trip through all training samples | `maxPasses` |
| Overfitting | Learning the examples, noise included, instead of the pattern | `testFraction` shows it |
| Regularization | Discouraging large weights | `lambda` |
