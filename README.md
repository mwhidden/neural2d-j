# neural2d-j
A neural net simulator in Java. The core logic of the neural net is based on neural2d, the work of David R. Miller (see https://github.com/davidrmiller/neural2d).


See [BUILDING.md](BUILDING.md) for how to compile and run it in detail, and [TUTORIAL.md](TUTORIAL.md) to learn how neural nets work with it.

## Build
Requires Maven and a JDK, version 8 to 25.

    mvn package

## Try it
    CP=neural2d-j/target/neural2d-j-0.1.0.1-SNAPSHOT.jar:jgl/target/jgl-2.4b4.jar
    java -cp $CP neural2d.Neural2D train examples/xor-net.xml examples/xor-samples.txt xor-trained.xml
    java -cp $CP neural2d.Neural2D validate xor-trained.xml examples/xor-samples.txt
    java -cp $CP neural2d.Neural2D run xor-trained.xml examples/xor-samples.txt

`examples/digits-*.xml` is a larger net that classifies 7x5 pixel digits. Use `--force` to overwrite a trained net. The `circle`, `shifted-digits` and `lines` examples show how the design of a net affects its results. The [tutorial](TUTORIAL.md) explores them.

## See it
    java -cp $CP neural2d.Neural2D --model run xor-trained.xml examples/xor-samples.txt
    java -cp $CP neural2d.Neural2D --plot --force train examples/xor-net.xml examples/xor-samples.txt xor-trained.xml

`--model` shows the layers, neurons and connections of a net as a rotating 3D model. `--plot` shows the output for all inputs from -1 to 1, and follows the training. It needs a net with one or two inputs and one output. Both work in every mode, and stay on the screen until you press Enter.

## Watch it learn
    java -cp $CP neural2d.Neural2D train examples/noisy-digits-net.xml examples/noisy-digits-samples.txt noisy-trained.xml --log noisy.csv

This holds back a quarter of the samples and logs the error after each pass, on the samples it trains with and on those it has never seen. Plot the columns of `noisy.csv` to compare them. Then change one setting and train again: the example has a fixed `<seed>`, so any difference is due to your change.

These `<trainingParams>` control a training run:

* `maxPasses`: give up after this many passes through the samples. The default, 0, is no limit.
* `testFraction`: the part of the samples to hold back, such as 0.25. The default is 0. `validate` measures every sample in the file it's given, including those that were trained with.
* `seed`: makes a run repeatable. The `--seed` option overrides it. Without either, each run differs, and prints the seed it used.

If the net reaches `errorThreshold`, those weights are saved. If it reaches `maxPasses`, diverges, or is interrupted with Ctrl-C, the weights of its best pass are saved: the one with the lowest error on the held back samples, or on the training samples if there are none. While training, the best weights are also saved about every 30 seconds.

The errors in the log don't include the `lambda` term, but `errorThreshold` applies to the training error with that term.

## Sample files
Samples are plain text. Each has the input values, a bar, and the target values:

    # XOR
    -1 -1 | -1
    -1  1 |  1

* The net determines how many values there must be. If its input layer is 1x2 and its output layer 1x1, each sample needs two inputs and one target.
* Each sample starts on a new line. It can continue on the next lines, but not after a blank line. The values of a layer with several rows and columns must be on one line, or on one line per row. See `examples/digits-samples.txt`.
* Separate values with spaces, tabs or commas. Text after a `#` is a comment.
* `run` doesn't need targets. Leave out the bar too.
* The input may be an image: `image: digit.bmp | 1 -1` (uncompressed, 24 bits per pixel). The path is relative to the sample file. A URL works too.

## Trained nets
Training writes a copy of the net file with `<weights>` added. Each layer has a table, with one line for each neuron, row by row:

    <layerWeights name="hidden">
      # bias  input(0,0)  input(0,1)
      -1.47    1.63       -1.63
      -1.37   -1.54        1.54
    </layerWeights>

A line has the weights of all connections *to* that neuron. The bias comes first, then the layers it gets its input from, in the order of the `<from>` elements. If a layer has a `<radius>`, its neurons are connected to different neurons, so each line starts with the row and column of its neuron, such as `(0,1):`.

## Configuration notes
* Sizes and radii are always `rows x columns`. A `<radius>` of `1x2` reaches 1 row up and down, and 2 columns left and right.
* Each layer names the layers that feed into it, with one or more `<from>` elements. The layers can be in any order in the file, but can't form a cycle.
* A `<convolve rows="3" cols="3">` layer applies a fixed matrix; its weights are not trained, and not listed under `<weights>`.
* Training stops when the average error over all training samples is below `errorThreshold`. `validate` uses the same test.
* If training stalls, lower `eta`: 0.01 is a good start, and layers with hundreds of neurons need less. After each pass, `eta` is raised if the error fell and lowered if it rose. Set `dynamicEta` to `false` to keep it fixed.
