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

In exercise 11 you'll make the problem harder, so that the design does make a difference.
</details>

**Exercise 9: Keeping weights small.** Use a `testFraction` of 0.8, and add `<lambda>1</lambda>`. This pulls all weights toward 0, which is meant to prevent overfitting. Try 10 and 100 as well. Does it help?

<details><summary>Answer</summary>

Not here. The training error rises, as you'd expect, but the test error doesn't fall. It goes from 0.030 to 0.037 without `lambda`, to 0.033 to 0.042 with 1, and 0.058 to 0.067 with 10. With 100 the net learns nothing, and gets about 8% correct, no better than guessing.

Not every technique helps with every problem. That's why you measure on held-back samples.
</details>

## Part 4: Designing a net

So far you mostly changed how a net *learns*. Now you'll change the net itself. There's no formula for the best design, but there are trade-offs you can learn to recognize:

| Choice | What you gain | What it costs |
|---|---|---|
| **More neurons in a layer** | The net can draw more complicated boundaries, and it's less likely to get stuck. | More weights to train, so it's slower. Beyond some point the results no longer improve. |
| **More layers** | Later layers combine what earlier layers found: lines into shapes, shapes into digits. This often takes fewer weights than one large layer. | The gradient passes through every layer on its way back. In a very deep net little of it is left, and the first layers hardly learn. |
| **A `<radius>`**, so neurons only see a patch | Far fewer weights on large images. | A neuron can't see how distant parts relate. Another layer has to combine them. |
| **A `<convolve>` filter** | You build in what you already know, so the net needs fewer examples. | It only helps if you chose the right filter, because training can't change it. |

Two numbers help you judge a design:

* **The number of weights.** The program prints the number of connections when it starts. The time for a pass grows with it. More weights than samples isn't always a problem, but it makes it easier to memorize the samples.
* **The gap between training and test results.** If both are bad, the net is too simple, or it's stuck. If only the test result is bad, it's memorizing: use a simpler net, more samples, or build in more knowledge.

A good way to work: start with one small hidden layer. Make it wider until the results stop improving, then try a second layer. Change one thing at a time, and use several seeds, because luck can make more difference than your change.

In these exercises `errorThreshold` is 0, so each net trains for a fixed number of passes. The message that the threshold wasn't reached is normal. Look at the `Best pass` line. Add `-s 1`, `-s 2` and so on to try other seeds.

**Exercise 10: How wide? See what neurons do.** `play/circle-samples.txt` has 200 points, and tells whether each is inside a circle. The net in `play/circle-net.xml` has 2 hidden neurons. Train it, and watch if you have a screen:

    n2d train play/circle-net.xml play/circle-samples.txt play/circle-trained.xml --plot --force

Then change the `<size>` of the hidden layer to `1x3`, `1x4`, `1x8` and `1x50`. How many neurons does it take, and why that many? What does the raised area look like?

<details><summary>Answer</summary>

Averages of 10 seeds:

| Hidden neurons | Connections | Test error |
|---|---|---|
| 1 | 5 | 0.41 |
| 2 | 9 | 0.27 |
| 3 | 13 | 0.07 |
| 4 | 17 | 0.09 |
| 8 | 33 | 0.08 |
| 50 | 201 | 0.07 |

This is what nets with 2, 3 and 50 neurons answered with seed 1. A `#` means inside:

    ...............................  ...............................  ...............................
    ...............................  ...............................  ...............................
    ...........................####  ..........############.........  .........#############.........
    ...............################  .......#################.......  ........#################......
    ...############################  ......##################.......  .......###################.....
    ###############################  ......##################.......  .......###################.....
    ###############################  .......################........  .......#################.......
    ###............................  ...........##########..........  .........############..........
    ...............................  ...............................  ...............................
    ...............................  ...............................  ...............................

Each hidden neuron draws one straight edge. Two edges make a strip that's open at one end. Three can enclose an area, like a triangle. Because `tanh` bends gradually, the corners come out round, so that's already close to a circle. More neurons can make it a little rounder, but the differences between 3 and 50 are smaller than those between seeds. The net with 50 took about 8 times as long to train.

So the number of neurons depends on the shape of the problem, not on the number of samples.
</details>

**Exercise 11: Wide or deep?** `play/shifted-digits-samples.txt` has 600 digits, but now each is shifted by up to a pixel, so a pixel by itself says little. Train the net in `play/shifted-digits-net.xml`, which has one hidden layer of 40 neurons:

    n2d train play/shifted-digits-net.xml play/shifted-digits-samples.txt play/shifted-trained.xml --force

Try smaller and larger layers. Then use several layers: copy the `<layer>`, give each a different name, and let each name the one before it in `<from>`. The `<from>` of the output must name the last one. Can you beat the layer of 40 with fewer weights?

<details><summary>Answer</summary>

| Hidden layers | Connections | Test accuracy | Time |
|---|---|---|---|
| none | 360 | 55% | 0.7 s |
| 10 | 470 | 59% | 1.1 s |
| 20 | 930 | 64% | 1.8 s |
| 40 | 1850 | 67% | 2.8 s |
| 140 | 6450 | 62% | 11 s |
| 20, 20 | 1350 | 70% | 2.6 s |
| 40, 40 | 3490 | 67% | 5.6 s |
| 20, 20, 20, 20 | 2190 | 71% | 3.7 s |
| 8 layers of 20 | 3870 | 61% | 5.8 s |
| 16 layers of 20 | 7230 | 11% | 8.6 s |
| 14x10 with 3x3 patches | 2538 | 61% | 8.8 s |

These are averages of 20 seeds (6 for the layers of 14x10 and 140, 10 for 16 layers). The averages of 20 seeds can be off by about 1%, and the others by about 2%. The times are for comparison only.

* **Without a hidden layer** the net does worst. For exercise 8 it was nearly enough, but shifting makes the problem much harder.
* **Wider** helps up to about 40 neurons. The layer of 140 takes much longer and isn't better.
* **Deeper** helps more. Two layers of 20 do better than one of 40, with fewer weights and in less time.
* **Too deep** goes wrong. Eight layers do worse than two, and 16 learn nothing at all: 11% is no better than guessing. Too little of the gradient reaches the first layers.
* **Patches** don't help here. They were meant for images that are much larger than a patch.

The best result is still only about 70%. Apart from the 16 layers, all nets do much better on the samples they trained with (73 to 91%), so more samples would help. They're not perfect there either: once a neuron is far out on the flat ends of `tanh`, it hardly learns from its mistakes. Some digits also lost a row or column when they were shifted.

These are averages. For a single seed, the layer of 40 got anything from 61 to 73%, and two layers of 20 got 59 to 78%. If you try only one seed, you may well draw the wrong conclusion.
</details>

**Exercise 12: Build in what you know.** `play/lines-samples.txt` has 300 pictures of 8x8 pixels with a short line somewhere. Is it vertical or horizontal? `play/lines-net.xml` has a hidden layer of 20 neurons that see the whole picture. It trains with only 100 of the pictures, because `testFraction` is 0.667:

    n2d train play/lines-net.xml play/lines-samples.txt play/lines-trained.xml --force

You know something that the net doesn't: a line looks the same everywhere. `play/lines-filter-net.xml` uses that. Two `<convolve>` layers apply a filter to every place in the picture. This one gives a high value where there's a vertical line, and about 0 in an empty or evenly filled area:

    -0.3 0.6 -0.3
    -0.3 0.6 -0.3
    -0.3 0.6 -0.3

Each filter is followed by a layer in which every neuron looks at just one filter output, and decides whether that's enough to call it a line. The output layer has two `<from>` elements, so it sees both. Look at it with `--model`, and train it:

    n2d train play/lines-filter-net.xml play/lines-samples.txt play/lines-trained.xml --force

Then find out:

1. What if you train with more pictures? Try a `testFraction` of 0.5 and 0.25.
2. What if you remove `isVertical` and `isHorizontal`, and connect the output directly to `vertical` and `horizontal`?

<details><summary>Answer</summary>

Test accuracy, averages of 10 seeds. Guessing gives 50%.

| Trained with | 100 | 150 | 225 |
|---|---|---|---|
| 20 neurons that see everything | 56% | 73% | 77% |
| 8x8 neurons with 3x3 patches | 58% | 75% | 85% |
| filters, directly to the output | 59% | 60% | 59% |
| filters, then a `tanh` layer | 85% | 93% | 95% |

The first two nets must learn what a line looks like *at each place separately*. With 100 pictures they've seen too few lines in most places. The filters know it everywhere from the start. The filter net has more connections, 1482 instead of 1342, but 968 of them belong to the filters. Only 514 weights are left to train.

Without the `tanh` layers the filters are useless, even with more pictures. A filter only multiplies and adds, and so does the output neuron before its own `tanh`. As in exercise 6, sums of sums are only sums. The net needs the bend to decide *per place* whether there's a line.

The filter doesn't make the net smarter, it replaces examples. With 1000 pictures in a separate test, the plain net got 96% and the filter net 98%.
</details>

### What carries over to other nets?

The trade-offs in this part apply to all neural nets. The numbers don't: they belong to these small problems and this simple way of training.

| True in general | Specific to these exercises |
|---|---|
| A net needs a bend between its layers. | 3 neurons are enough (for a circle). |
| Extra neurons help less and less. | 140 neurons do worse than 40. |
| Depth can do more with fewer weights. | Two to four layers are best, and 16 learn nothing. |
| Built-in knowledge replaces examples. | You have to choose the filters yourself. |
| Results depend on luck, so compare averages, on samples the net hasn't seen. | About 70% of the shifted digits is the best you can do. |

Two different things can limit a net. One is what it *could* do: two edges can't enclose an area, however well you train. That's true in any program. The other is what training manages to *find*. The 16 layers could recognize digits, but the gradient doesn't get through to teach them. Limits of that kind move when training methods improve. Modern nets often have more than 100 layers. They use better starting weights, other transfer functions and other ways to measure the error, and *shortcuts* that let the gradient skip layers.

You can try a shortcut here. Make a net with 16 layers of 20 for the shifted digits, and give the output layer a second source, the second hidden layer (use the names of your own layers):

    <from>hidden16</from>
    <from>hidden2</from>

In our test with 10 seeds, that one line raised the accuracy from 11% to 68%. That's about as good as two layers alone, so the other 14 layers no longer hurt, but they don't help either. This problem is too small to need them.

### What about real image recognizers?

They're *convolutional* nets, and they combine all of these ideas. They have many layers of filters, each with a bend after it. The difference is that they *learn* the filters: one set of weights is shared by every place in the image. This program can't do that. Its `<convolve>` filters are fixed, and neurons with a `<radius>` each learn their own weights. That's fine for seeing why filters work, but for photos you'd need another program.

## Part 5: Projects

**Exercise 13: Teach it a letter.** Draw the letter A in 7 rows of 5 pixels, and add it to `play/digits-samples.txt`. You'll need an 11th output, so add a target to *all* samples, and change the output size in `play/digits-net.xml`. Then remove some pixels from a digit, and use `run` to see what the net makes of it.

**Exercise 14: Another filter.** Add a layer to a digits net that detects vertical lines, between the input and the hidden layer:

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

**Exercise 15: Your own problem.** Pick something with a few numbers as input and an answer you can check, such as whether a point lies inside a ring (a circle with a hole). Scale the inputs to about -1 to 1. Make a few hundred samples, one per line (a spreadsheet can write them if you save the bar as a column of its own), hold back a quarter, and find the smallest net that does well.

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
| Radius | Size of the patch that a neuron sees | `<radius>` |
| Filter, or convolution | The same weights applied at every place | `<convolve>` |
| Regularization | Discouraging large weights | `lambda` |
